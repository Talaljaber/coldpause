"""Loss after every epoch, on training users and on VALIDATION users, for the four kinds of network.

Run from the project folder:  .venv/Scripts/python.exe src/learning_curves.py
For the pictures only. No setting was chosen with it, and test users are never loaded into a network.
It repeats the training loop of neural.py, because that file was frozen before the final test. To show that it is
the same training, the running loss must equal the one saved in results/loss_curves.json.
Writes results/learning_curves.json and results/example_session.json (the memory of the GRU in one session).
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
RESULTS = Path(__file__).resolve().parent.parent / "results"
FOLDS, WORKERS, CAP = 5, 3, 200
NETWORKS = {"gru_plus": {}, "lstm_plus": {"cell": "lstm"}, "tcn_plus": {"cell": "tcn", "hidden": 32},
            "transformer_plus": {"cell": "transformer", "lr": 0.001}}  # as in experiment.py


def mean_loss(net, parts, tool, X, y, use):
    """Mean loss per counted pause with dropout switched off."""
    import torch
    total = count = 0.0
    net.eval()
    with torch.no_grad():
        for rows, mask in parts:
            mask = torch.from_numpy(mask & use[rows])
            each = torch.nn.functional.binary_cross_entropy_with_logits(net(tool[rows], X[rows])[mask], y[rows][mask], reduction="none")
            total, count = total + float(each.sum()), count + len(each)
    return total / count


def train_and_watch(job):
    name, k = job
    import torch
    from torch import nn
    from neural import BATCH, DEFAULT, PIECE, PauseNet, batches, pieces
    from validate import validation_rounds
    torch.set_num_threads(1)
    _, inputs, valid = next(validation_rounds(rounds=[k]))
    s = {**DEFAULT, **NETWORKS[name]}
    torch.manual_seed(0)
    random = np.random.default_rng(0)
    use = inputs.fit & inputs.counted
    X = inputs.plus(CAP)
    X = torch.from_numpy(((X - X[use].mean(0)) / (X[use].std(0) + 1e-6)).astype(np.float32))
    tool, y = torch.from_numpy(inputs.tool.astype(np.int64)), torch.from_numpy(inputs.y.astype(np.float32))
    net = PauseNet(X.shape[1], s["cell"], True, s["hidden"])
    optimiser = torch.optim.AdamW(net.parameters(), lr=s["lr"], weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, s["epochs"])
    training = [(r, m) for r, m in batches(pieces(inputs.table, inputs.fit, PIECE), BATCH) if (m & use[r]).any()]
    watching = list(batches(pieces(inputs.table, valid, PIECE), 64))
    both = lambda: (mean_loss(net, training, tool, X, y, use), mean_loss(net, watching, tool, X, y, valid & inputs.counted))
    seen, running = [both()], []  # seen[0] is before any training
    for _ in range(s["epochs"]):
        net.train()
        total = count = 0.0
        for i in random.permutation(len(training)):
            rows, mask = training[i]
            mask = torch.from_numpy(mask & use[rows])
            each = nn.functional.binary_cross_entropy_with_logits(net(tool[rows], X[rows])[mask], y[rows][mask], reduction="none")
            optimiser.zero_grad()
            each.mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            total, count = total + float(each.detach().sum()), count + len(each)
        schedule.step()
        running.append(total / count)
        seen.append(both())
    saved = json.loads((RESULTS / "loss_curves.json").read_text())[f"{name} round {k} seed 0"]
    gap = float(np.abs(np.array(saved) - running).max())
    result = {"train": [a for a, _ in seen], "validation": [b for _, b in seen], "gap_to_saved_run": gap,
              "learned_numbers": sum(p.numel() for p in net.parameters())}
    return name, k, result, example(net, inputs, valid, tool, X) if (name, k) == ("gru_plus", 0) else None


def example(net, inputs, valid, tool, X):
    """What the GRU remembers in one session. The session is picked by a rule, so it is not a lucky one: of all validation
    sessions with 60 to 128 pauses, all counted, and 20% to 40% long, the one whose loss is in the middle."""
    import torch
    from neural import PIECE, pieces
    found = []
    with torch.no_grad():
        for rows in pieces(inputs.table, valid, PIECE):
            y = inputs.y[rows]
            whole = inputs.table["round"].to_numpy()[rows][0] <= 1
            if 60 <= len(rows) <= PIECE and whole and inputs.counted[rows].all() and 0.2 <= y.mean() <= 0.4:
                p = torch.sigmoid(net(tool[rows][None], X[rows][None]))[0].numpy()
                found.append((float(-np.log(np.where(y == 1, p, 1 - p)).mean()), int(rows[0]), rows, p))
    found.sort(key=lambda f: f[:2])
    loss, _, rows, p = found[len(found) // 2]
    with torch.no_grad():
        state, _ = net.memory(torch.cat([net.tool(tool[rows]), X[rows]], dim=-1)[None])
    return {"candidates": len(found), "loss": loss, "p": p.tolist(), "long": inputs.y[rows].tolist(),
            "tool": inputs.table["tool"].iloc[rows].tolist(), "pause_ms": inputs.table["pause_ms"].iloc[rows].tolist(),
            "state": np.round(state[0].numpy(), 4).tolist()}


def main():
    out = {name: {} for name in NETWORKS}
    with ProcessPoolExecutor(WORKERS) as pool:
        for name, k, result, picture in pool.map(train_and_watch, [(n, k) for n in NETWORKS for k in range(FOLDS)]):
            out[name][str(k)] = result
            print(f"{name} round {k}: validation loss {result['validation'][0]:.3f} -> {result['validation'][-1]:.3f}, "
                  f"largest gap to the saved run {result['gap_to_saved_run']:.1e}", flush=True)
            if picture:
                (RESULTS / "example_session.json").write_text(json.dumps(picture) + "\n")
    (RESULTS / "learning_curves.json").write_text(json.dumps(out, indent=1) + "\n")
    assert max(r["gap_to_saved_run"] for n in out.values() for r in n.values()) < 1e-6, "not the same training as before"


if __name__ == "__main__":
    main()
