"""Tries to catch the inputs using something they must not know. Stops at the first problem.

Run from the project folder:  .venv/Scripts/python.exe src/check_features.py
"""
import json

import numpy as np

from features import RATE_WEIGHT, Inputs, command_record, finished_pauses, load_table, user_weights
from simple_models import local_trees
from validate import ROOT, split


def check(name, ok):
    print("ok  " if ok else "FAIL", name)
    if not ok:
        raise SystemExit(1)


def main():
    # Small example. Pause 0 ends at 10, pause 1 lasts 0 ms, pause 2 is not counted, pause 3 starts exactly at 10.
    order, done = finished_pauses(np.array([0, 5, 6, 10]), np.array([10, 5, 7, 20]), np.array([True, True, False, True]))
    check("example: only finished, counted, earlier pauses are seen", order.tolist() == [1, 0] and done.tolist() == [0, 0, 1, 2])

    table = load_table()
    folds = json.loads((ROOT / "results" / "folds.json").read_text())
    kept, train, valid = split(table, folds, 0)
    check("no test user is in the table", not set(kept["user"]) & {u for u in folds if folds[u] == 0})
    inputs = Inputs(kept, train)
    random = np.random.default_rng(0)

    # The user record again, straight from its definition.
    start, end, users = (kept[c].to_numpy() for c in ("start_ms", "end_ms", "user"))
    same = True
    for i in random.choice(len(kept), 400, replace=False):
        past = inputs.counted & (users == users[i]) & (end <= start[i])
        past[i:] &= start[i:] < start[i]  # a later row, or the row itself, may only count if it started earlier
        mine = past & (inputs.tool == inputs.tool[i])
        same &= inputs.record[i].tolist() == [mine.sum(), inputs.y[mine].sum(), past.sum(), inputs.y[past].sum()]
    check("user record equals its definition on 400 random rows", bool(same))

    # The rates again, straight from their definition.
    same = True
    for i in random.choice(len(kept), 400, replace=False):
        others = inputs.counted & np.isin(users, list(train)) & (users != users[i])
        g, tool = inputs.y[others].mean(), others & (inputs.tool == inputs.tool[i])
        same &= np.isclose(inputs.overall[i], g)
        same &= np.isclose(inputs.tool_rate[i], (inputs.y[tool].sum() + RATE_WEIGHT * g) / (tool.sum() + RATE_WEIGHT))
    check("rates leave out the row's own user on 400 random rows", bool(same))

    # Change the future of one validation user: make every pause after some moment short if it was long, and the reverse.
    user = max(valid, key=lambda u: (users == u).sum())
    rows = np.flatnonzero(users == user)
    moment = start[rows[len(rows) // 2]]
    changed = kept.copy()
    future = (users == user) & (end > moment)
    changed.loc[future, "pause_ms"] = np.where(inputs.y[future] == 1, 0, 9000)
    changed.loc[future, "end_ms"] = np.maximum(changed.loc[future, "start_ms"] + changed.loc[future, "pause_ms"], moment + 1)
    after = Inputs(changed, train)
    before_moment = (users == user) & (start <= moment)
    X1, X2 = inputs.with_record(200), after.with_record(200)
    check("the change really changed later inputs", not np.array_equal(X1[rows], X2[rows]))
    check("changing the future leaves this user's earlier inputs alone", np.array_equal(X1[before_moment], X2[before_moment]))
    check("changing a validation user leaves every other user alone", np.array_equal(X1[users != user], X2[users != user]))
    p1, p2 = (local_trees(x, {"max_iter": 20}, [user]) for x in (inputs, after))
    check("changing the future leaves model 7's earlier predictions alone", np.array_equal(p1[before_moment], p2[before_moment]))
    # Model 7 again, at the moment of a fit: change every pause that had not ended yet. Only cases where a pause
    # among the user's first `size` was still running at that moment can show a mistake, so look for those.
    same, y, cases = True, inputs.y.copy(), 0
    for u in np.unique(users):
        rows_of_user = np.flatnonzero(users == u)
        order, done = finished_pauses(start[rows_of_user], end[rows_of_user], inputs.counted[rows_of_user])
        for size in (50, 100, 200, 400):
            if cases == 12 or done.max() < size or set(order[:size]) == set(np.sort(order)[:size]):
                continue
            row = rows_of_user[np.argmax(done >= size)]
            before = local_trees(inputs, {"max_iter": 20}, [u])[row]
            inputs.y = np.where((users == u) & (end > start[row]), 1 - y, y)
            same &= before == local_trees(inputs, {"max_iter": 20}, [u])[row]
            inputs.y, cases = y, cases + 1
    check(f"model 7 is never fitted on a pause that is still running ({cases} cases)", bool(same) and cases == 12)
    check("counts above the cap look like the cap", X1[:, -3].max() <= np.log1p(200) + 1e-6 and X1[:, -1].max() <= np.log1p(200) + 1e-6
          and inputs.record[:, 0].max() > 200)
    renamed = kept.copy()
    renamed.loc[~np.isin(users, list(train)), "tool"] = "SomethingNew"
    check("the tool list comes from training users only", np.array_equal(Inputs(renamed, train).tool[inputs.fit], inputs.tool[inputs.fit]))
    w = user_weights(np.array(["a"] * 800 + ["b"] * 200 + ["c"] * 10), np.arange(1010) < 1000)
    check("user weights: 4 times the pauses, half the weight, average 1", np.isclose(w[800] / w[0], 2) and np.isclose(w[:1000].mean(), 1) and w[-1] == 0)

    P1, P2 = inputs.plus(200), after.plus(200)
    check("changing the future leaves this user's earlier richer inputs alone", np.array_equal(P1[before_moment], P2[before_moment]))
    check("the change really changed later richer inputs", not np.array_equal(P1[rows, X1.shape[1]:], P2[rows, X1.shape[1]:]))
    extra, same = command_record(kept, inputs.y), True
    log, tools, chars = np.log1p(kept["pause_ms"].to_numpy() / 1000), kept["tool"].to_numpy(), kept["tool_chars"].to_numpy()
    for i in random.choice(len(kept), 300, replace=False):
        mine = inputs.counted & (users == users[i]) & (np.arange(len(kept)) < i)
        ended = mine & (end <= start[i])
        tool = np.flatnonzero(ended & (tools == tools[i]))
        command = tool[chars[tool] == chars[i]]
        same &= np.allclose(extra[i, [0, 1, 3, 5, 6]], [len(command), inputs.y[command].sum(), log[tool].mean() if len(tool) else 0,
                                                        (mine & (end > start[i])).sum(), len(tool)])
        for column, group in ((2, command), (4, tool)):
            latest = log[group[end[group] == end[group].max()]] if len(group) else [-1.0]
            same &= bool(np.isclose(extra[i, column], latest).any())
    check("command record equals its definition on 300 random rows", bool(same))
    s1, s2 = inputs.session_summary(), after.session_summary()
    check("changing the future leaves earlier session summaries alone", np.array_equal(s1[before_moment], s2[before_moment]))
    i = int(np.argmax(kept["round"].to_numpy() * (users == user)))
    past = ((kept["session"] == kept["session"][i]) & (kept["round"] < kept["round"][i])).to_numpy()
    expected = [np.log1p(past.sum()), inputs.y[past].mean(), np.log1p(kept["pause_ms"][past] / 1000).mean()]
    check("session summary equals its definition", np.allclose(s1[i], expected, rtol=1e-4))
    print("all checks passed")


if __name__ == "__main__":
    main()
