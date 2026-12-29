"""Checks that the networks cannot see the future or a label they must not use.

Run from the project folder:  .venv/Scripts/python.exe src/check_neural.py
"""
import numpy as np
import pandas as pd
import torch

from check_features import check
from features import Inputs, load_table
from neural import PauseNet, fit_predict, pieces
from scoring import score_all
from tune import pick


def main():
    torch.manual_seed(0)
    tool, numbers = torch.randint(0, 41, (2, 12)), torch.randn(2, 12, 15)
    for cell, use_memory in (("gru", True), ("lstm", True), ("gru", False), ("tcn", True), ("transformer", True)):
        net = PauseNet(15, cell, use_memory, 64).eval()
        name = f"{cell}, memory {use_memory}"
        with torch.no_grad():
            first = net(tool, numbers)
            later = numbers.clone()
            later[:, 7:] += 5
            check(f"{name}: a later pause does not change an earlier score", torch.allclose(first[:, :7], net(tool, later)[:, :7]))
            earlier = numbers.clone()
            earlier[:, :3] += 5
            moved = not torch.allclose(first[:, 7:], net(tool, earlier)[:, 7:], atol=1e-6)
            check(f"{name}: earlier pauses matter exactly when there is memory", moved == use_memory)

    # A small real table: 6 users with a moderate number of pauses, those with most copied rows first.
    table = load_table()
    sizes = table["user"].value_counts()
    copied = (table["counted"] == 0).groupby(table["user"]).sum()
    chosen = sorted(sizes[(sizes > 300) & (sizes < 6000)].index, key=lambda u: (-copied[u], u))[:6]
    table = table[table["user"].isin(chosen)].reset_index(drop=True)
    inputs = Inputs(table, chosen[:4])
    valid = table["user"].isin(chosen[4:]).to_numpy()
    parts = pieces(table, valid, 128)
    check("every wanted row is in exactly one piece", sorted(np.concatenate(parts)) == np.flatnonzero(valid).tolist())
    check("a piece is one session in round order", all(
        table["session"].iloc[part].nunique() == 1 and table["round"].iloc[part].is_monotonic_increasing for part in parts))

    X = inputs.with_record(200)
    quick = {"epochs": 2}
    p1, curve, net = fit_predict(inputs, X, quick, 0, valid)
    check("dropout is off when predicting", not net.training)
    check("same seed, same result", np.array_equal(p1, fit_predict(inputs, X, quick, 0, valid)[0], equal_nan=True))
    check("training lowers the loss", curve[-1] < curve[0])
    check("only the wanted rows are predicted", np.array_equal(~np.isnan(p1), valid))
    hidden = ~(inputs.fit & inputs.counted)
    check("there are copied rows in the training sessions", bool((inputs.fit & ~inputs.counted).any()))
    inputs.y = np.where(hidden, 1 - inputs.y, inputs.y)
    check("flipping validation labels and copied rows' labels changes nothing",
          np.array_equal(p1, fit_predict(inputs, X, quick, 0, valid)[0], equal_nan=True))
    inputs.y = np.where(hidden, 1 - inputs.y, inputs.y)
    moved = X.copy()
    moved[hidden] += 3
    weights = [w.clone() for w in net.state_dict().values()]
    copies = inputs.fit & ~inputs.counted  # copied rows are read as history, so only validation rows may change here
    moved[copies] = X[copies]
    again = fit_predict(inputs, moved, quick, 0, valid)[2].state_dict().values()
    check("changing validation users' inputs leaves the trained network alone", all(torch.equal(a, b) for a, b in zip(weights, again)))

    # The scores by hand: user a has 1100 pauses, so every part has rows. User b has 1 and is left out of the average.
    n = 1100
    small = pd.DataFrame({"user": ["a"] * n + ["b"], "counted": 1, "user_pos": [*range(n), 0], "n_tools": [1, 0] * (n // 2) + [1]})
    y, p = np.zeros(n + 1, int), np.linspace(0.1, 0.4, n + 1)
    y[[0, 1, n]], p[[0, 5, 1]] = 1, [0.9, 0.8, 0.7]  # user b's long pause is missed. Ranked in user a: long, short, long, so precision is 1 and 2/3 at the two hits
    s = score_all(small, y, p)["all"]
    check("scores equal a sum done by hand", np.isclose(s["user_pr_auc"], (1 + 2 / 3) / 2) and s["users_in_average"] == 1
          and np.allclose([s["precision"], s["recall"], s["f1"], s["accuracy"]], [2 / 3, 2 / 3, 2 / 3, (n - 1) / (n + 1)]))

    def run(score):
        return {"result": {"all": {"user_pr_auc": score}}}
    a, b, c = run(0.80), run(0.803), run(0.81)
    check("tuning keeps the current setting unless the gain is above the bar", pick(a, [b], 0.004) is a and pick(a, [b, c], 0.004) is c)
    print("all checks passed")


if __name__ == "__main__":
    main()
