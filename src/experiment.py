"""The implement - evaluate - keep or kill loop, on VALIDATION users only.

Run from the project folder:  .venv/Scripts/python.exe src/experiment.py run       (train what is missing)
                              .venv/Scripts/python.exe src/experiment.py combine   (combine saved predictions)
                              .venv/Scripts/python.exe src/experiment.py report    (write results/MODEL_LOG.md)
Predictions are kept in data/predictions/, so a killed model can be used again later without training.
"""
import collections
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"  # one thread per worker; must be set before torch and sklearn load
ROOT = Path(__file__).resolve().parent.parent
RESULTS, SAVED = ROOT / "results", ROOT / "data" / "predictions"
FOLDS, WORKERS, CAP = 5, 4, 200
PARTS = ["all", "after_tool", "after_no_tool", "first_50", "50_to_200", "200_to_1000", "over_1000"]

# name: (inputs, settings). Settings that are not given have their default value.
TRAINED = {
    "trees": ("record", {}),
    "gru": ("record", {}),
    "lstm": ("record", {"cell": "lstm"}),
    "trees_plus": ("plus", {}),
    "gru_plus": ("plus", {}),
    "lstm_plus": ("plus", {"cell": "lstm"}),
    "gru_no_memory_plus": ("plus", {"use_memory": False}),
    "tcn_plus": ("plus", {"cell": "tcn", "hidden": 32}),
    "transformer_plus": ("plus", {"cell": "transformer", "lr": 0.001}),
    "trees_no_record": ("base", {}),
    "trees_plus_no_record": ("plus_no_record", {}),
    "gru_plus_no_record": ("plus_no_record", {}),
}
# name: (rule, members). "mean" averages the log-odds. "tie" lets the third member decide when the first two disagree.
# "early" uses the first member for a user's first 50 pauses and the second member after that.
COMBINED = {
    "mean gru+trees": ("mean", ["gru_plus", "trees_plus"]),
    "mean lstm+trees": ("mean", ["lstm_plus", "trees_plus"]),
    "mean tcn+trees": ("mean", ["tcn_plus", "trees_plus"]),
    "mean transformer+trees": ("mean", ["transformer_plus", "trees_plus"]),
    "mean gru+lstm": ("mean", ["gru_plus", "lstm_plus"]),
    "mean gru+trees+lstm": ("mean", ["gru_plus", "trees_plus", "lstm_plus"]),
    "mean gru+trees+tcn": ("mean", ["gru_plus", "trees_plus", "tcn_plus"]),
    "mean gru+trees+transformer": ("mean", ["gru_plus", "trees_plus", "transformer_plus"]),
    "tie gru,trees by lstm": ("tie", ["gru_plus", "trees_plus", "lstm_plus"]),
    "tie gru,trees by tcn": ("tie", ["gru_plus", "trees_plus", "tcn_plus"]),
    "tie gru,trees by transformer": ("tie", ["gru_plus", "trees_plus", "transformer_plus"]),
    "mean gru+trees no record": ("mean", ["gru_plus_no_record", "trees_plus_no_record"]),
    "mean gru+trees tuned": ("mean", ["gru_plus_tuned", "trees_plus_tuned"]),
    "mean gru+trees tuned, old inputs": ("mean", ["gru_tuned", "trees_tuned"]),
    "early trees_no_record": ("early", ["trees_no_record", "mean gru+trees"]),
    "early trees_plus_no_record": ("early", ["trees_plus_no_record", "mean gru+trees"]),
    "early mean no record": ("early", ["mean gru+trees no record", "mean gru+trees"]),
}
# Who each candidate must beat. A combination must beat its own best member.
RIVAL = {
    "gru_no_record": "gru", "trees_no_record": "trees", "gru_no_memory": "gru", "lstm": "gru", "trees_with_summary": "trees",
    "trees_plus": "trees", "gru_plus": "gru", "lstm_plus": "gru_plus", "gru_no_memory_plus": "gru_plus",
    "tcn_plus": "gru_plus", "transformer_plus": "gru_plus",
    "trees_plus_no_record": "trees_plus", "gru_plus_no_record": "gru_plus",
    "gru_tuned": "gru", "trees_tuned": "trees", "gru_plus_tuned": "gru_plus", "trees_plus_tuned": "trees_plus",
    "mean gru+trees tuned": "mean gru+trees", "early trees_no_record": "mean gru+trees",
    "early trees_plus_no_record": "mean gru+trees", "early mean no record": "mean gru+trees",
}
ALWAYS_KEPT = {"0 tool or not", "1 local table", "2 tool table", "7 local trees", "trees", "gru"}


def file_of(name, k):
    return SAVED / f"{name}_round{k}.npy"


def train_group(k, names):
    import torch
    from neural import fit_predict
    from scoring import score_all
    from simple_models import trees
    from validate import validation_rounds
    torch.set_num_threads(1)
    _, inputs, rows = next(validation_rounds(rounds=[k]))
    X = {"record": inputs.with_record(CAP), "plus": inputs.plus(CAP), "base": inputs.base,
         "plus_no_record": inputs.plus_no_record()}
    done = []
    for name in names:
        kind, settings = TRAINED[name]
        began, curve = time.time(), None
        if name.startswith("trees"):
            p = trees(inputs, X[kind], settings)
        else:
            p, curve, _ = fit_predict(inputs, X[kind], settings, 0, rows)
        np.save(file_of(name, k), p[rows])
        result = score_all(inputs.table[rows], inputs.y[rows], p[rows])
        done.append((name, k, {"inputs": kind, **settings}, result, time.time() - began, curve))
    return done


def run():
    from validate import write_log
    SAVED.mkdir(exist_ok=True)
    jobs = []
    for k in range(FOLDS):
        missing = [n for n in TRAINED if not file_of(n, k).exists()]
        jobs += [(k, part) for part in (missing[::2], missing[1::2]) if part]
    curves = json.loads((RESULTS / "loss_curves.json").read_text())
    with ProcessPoolExecutor(WORKERS) as pool:
        for job in as_completed([pool.submit(train_group, k, names) for k, names in jobs]):
            for name, k, settings, result, seconds, curve in job.result():
                write_log(name, settings, k, result, seconds, 0)
                if curve:
                    curves[f"{name} round {k} seed 0"] = curve
                print(f"round {k} {name:22} {result['all']['user_pr_auc']:.4f}  {seconds:.0f} s", flush=True)
    (RESULTS / "loss_curves.json").write_text(json.dumps(curves, indent=1, sort_keys=True) + "\n")


def join(rule, members, position):
    """members: one array of probabilities per model. position: how many pauses of the user came before."""
    if rule == "early":
        return np.where(position < 50, members[0], members[1])
    odds = [np.log(p / (1 - p)) for p in np.clip(members, 1e-6, 1 - 1e-6)]
    if rule == "tie":
        a, b, c = odds
        third_is_with_a = (a > 0) == (c > 0)
        agree = (a > 0) == (b > 0)
        mixed = np.where(agree, (a + b) / 2, np.where(third_is_with_a, (a + c) / 2, (b + c) / 2))
    else:
        mixed = np.mean(odds, axis=0)
    return 1 / (1 + np.exp(-mixed))


def combine():
    from features import labels, load_table
    from scoring import score_all
    from validate import split, write_log
    table = load_table()
    folds = json.loads((RESULTS / "folds.json").read_text())
    for k in range(FOLDS):
        kept, _, valid = split(table, folds, k)
        part = kept[kept["user"].isin(valid)]
        for name, (rule, members) in COMBINED.items():
            if not all(file_of(m, k).exists() for m in members):
                continue
            p = join(rule, [np.load(file_of(m, k)) for m in members], part["user_pos"].to_numpy())
            np.save(file_of(name, k), p)
            write_log(name, {"members": members}, k, score_all(part, labels(part, 5), p), 0, 0)


def report():
    """Reads the whole log and writes one readable page. Nothing is typed by hand."""
    bar = float(np.mean(list(json.loads((RESULTS / "noise_bar.json").read_text()).values())))
    seeds = collections.defaultdict(dict)  # the default GRU's first-50 score for each round and seed
    for row in csv.DictReader(open(RESULTS / "validation_log.csv")):
        if row["model"] == "gru" and row["part"] == "first_50":
            seeds[row["round"]][row["seed"]] = float(row["user_pr_auc"])
    early_bar = float(np.mean([max(s.values()) - min(s.values()) for s in seeds.values()]))
    runs = collections.defaultdict(lambda: collections.defaultdict(dict))
    for row in csv.DictReader(open(RESULTS / "validation_log.csv")):
        if row["seed"] == "0" and not row["model"].endswith("(tuning)"):  # a later run of the same model and round replaces an earlier one
            runs[row["model"]][row["part"]][int(row["round"])] = row

    def values(name, part, column="user_pr_auc"):
        return np.array([float(runs[name][part][k][column]) for k in range(FOLDS)])

    def mean(name, part, column="user_pr_auc"):
        return float(np.nanmean(values(name, part, column)))

    verdicts = {}
    for name in runs:
        rival = RIVAL.get(name) or (max(COMBINED[name][1], key=lambda m: mean(m, "all")) if name in COMBINED else None)
        if rival is None or name in ALWAYS_KEPT:
            verdicts[name] = ("reference", "-", "always reported")
            continue
        part, need = ("first_50", early_bar) if name.startswith("early") else ("all", bar)
        gain = values(name, part) - values(rival, part)
        wins = int((gain > 0).sum())
        keep = gain.mean() > need and wins >= 4
        why = f"{part}: {gain.mean():+.4f} (needs more than {need:.4f}), better in {wins} of {FOLDS} rounds (needs 4)"
        verdicts[name] = ("KEEP" if keep else "KILL", rival, why)

    lines = ["# Every model tried", "",
             "Written by `src/experiment.py report` from `validation_log.csv`. Validation users only: these are not final results.",
             "Scores are per-user PR-AUC, the mean of 5 rounds, seed 0, unless the column says something else.", "",
             "## Scores", "", "| Model | " + " | ".join(PARTS) + " | F1 | accuracy |", "|---" * (len(PARTS) + 3) + "|"]
    ranked = sorted(runs, key=lambda n: -mean(n, "all"))
    for name in ranked:
        cells = [f"{mean(name, p):.3f}" for p in PARTS] + [f"{mean(name, 'all', c):.3f}" for c in ("f1", "accuracy")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Keep or kill", "", "| Model | Decision | Rival | Why |", "|---|---|---|---|"]
    lines += [f"| {n} | {verdicts[n][0]} | {verdicts[n][1]} | {verdicts[n][2]} |" for n in ranked]
    lines += ["", "## Best at each part", "", "A killed model that leads here may fill a gap in a combination.", "",
              "| Part | Best three |", "|---|---|"]
    for part in PARTS:
        best = sorted(runs, key=lambda n: -mean(n, part))[:3]
        lines.append(f"| {part} | " + ", ".join(f"{n} {mean(n, part):.3f} ({verdicts[n][0].lower()})" for n in best) + " |")
    lines += ["", "## What each killed model still does better than its rival", "",
              f"Parts where it gains more than the noise bar ({bar:.4f}) in at least 4 of 5 rounds. Looking at many parts finds some by luck.", ""]
    for name in ranked:
        if verdicts[name][0] == "KILL":
            rival = verdicts[name][1]
            gains = {p: values(name, p) - values(rival, p) for p in PARTS[1:]}
            good = [f"{p} {g.mean():+.3f}" for p, g in gains.items() if g.mean() > bar and (g > 0).sum() >= 4]
            lines.append(f"- **{name}** (rival {rival}): " + (", ".join(good) if good else "nothing"))
    (RESULTS / "MODEL_LOG.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    steps = {"run": run, "combine": combine, "report": report}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
