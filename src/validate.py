"""Runs models on VALIDATION users only. This is the only script used while choosing models and settings.

Run from the project folder:  .venv/Scripts/python.exe src/validate.py
For each round k, the rows of test fold k are removed before anything is computed.
Every run is added to results/validation_log.csv, so the report can say how many settings were tried.
"""
import csv
import json
import time
from pathlib import Path

import numpy as np

import simple_models as simple
from features import Inputs, load_table
from scoring import score_all

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "results" / "validation_log.csv"
FOLDS = 5


def split(table, folds, k):
    """The table without test fold k, and the training and validation users."""
    fold = table["user"].map(folds)
    kept = table[fold != k].reset_index(drop=True)
    valid = {u for u in folds if folds[u] == (k + 1) % FOLDS}
    train = {u for u in folds if folds[u] not in (k, (k + 1) % FOLDS)}
    assert set(kept["user"]) == train | valid and not train & valid
    return kept, train, valid


def validation_rounds(threshold_s=5, rounds=range(FOLDS)):
    """For each round: its number, its Inputs, and which rows belong to validation users."""
    table = load_table()
    folds = json.loads((ROOT / "results" / "folds.json").read_text())
    for k in rounds:
        kept, train, valid = split(table, folds, k)
        yield k, Inputs(kept, train, threshold_s), kept["user"].isin(valid).to_numpy()


def record(model, settings, k, inputs, rows, p, seconds, seed=0):
    """Scores one run on the validation rows and adds it to the log."""
    result = score_all(inputs.table[rows], inputs.y[rows], p[rows])
    write_log(model, settings, k, result, seconds, seed)
    return result


def write_log(model, settings, k, result, seconds, seed):
    is_new = not LOG.exists()
    with open(LOG, "a", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if is_new:
            writer.writerow(["model", "settings", "round", "seed", "seconds", "part", *result["all"]])
        for part, values in result.items():
            writer.writerow([model, json.dumps(settings, sort_keys=True), k, seed, round(seconds, 1), part,
                             *(round(v, 5) for v in values.values())])


def main():
    totals = {}
    for k, inputs, rows in validation_rounds():
        valid = np.unique(inputs.users[rows])
        runs = {
            "0 tool or not": ({}, lambda: simple.tool_or_not(inputs)),
            "1 local table": ({}, lambda: simple.local_table(inputs)),
            "2 tool table": ({}, lambda: simple.tool_table(inputs)),
            "3 trees": ({"max_iter": 100}, lambda: simple.trees(inputs, inputs.base, {})),
            "5 trees + user": ({"max_iter": 100, "cap": 200}, lambda: simple.trees(inputs, inputs.with_record(200), {})),
            "7 local trees": ({"max_iter": 100}, lambda: simple.local_trees(inputs, {}, valid)),
        }
        for name, (settings, run) in runs.items():
            began = time.time()
            p = run()
            result = record(name, settings, k, inputs, rows, p, time.time() - began)
            totals.setdefault(name, []).append(result)
        print(f"round {k} done", flush=True)

    # The average over rounds gives every round the same weight.
    print("\nvalidation, per-user PR-AUC (mean of 5 rounds)")
    parts = ["all", "after_tool", "after_no_tool", "first_50", "50_to_200", "200_to_1000", "over_1000"]
    print(" " * 16, *[p.rjust(13) for p in parts])
    for name, results in totals.items():
        print(name.ljust(16), *[f"{np.nanmean([r[p]['user_pr_auc'] for r in results]):13.3f}" for p in parts])


if __name__ == "__main__":
    main()
