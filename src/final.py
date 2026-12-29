"""The final test.

Run from the project folder:  .venv/Scripts/python.exe src/final.py rehearse   validation users; also sets the cutoffs
                              .venv/Scripts/python.exe src/final.py test       TEST users; works only once
                              .venv/Scripts/python.exe src/final.py scores test      scores from saved predictions
Both runs use the same code. Only the users that are fitted and predicted differ.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"  # one thread per worker; must be set before torch and sklearn load
ROOT = Path(__file__).resolve().parent.parent
RESULTS, SAVED = ROOT / "results", ROOT / "data" / "final"
FOLDS, WORKERS, CAP = 5, 4, 200

# name: (kind, inputs, whose tuned settings, fixed settings)
MODELS = {
    "0 tool or not": ("tool_or_not",), "1 local table": ("local_table",), "2 tool table": ("tool_table",),
    "3 trees no record": ("trees", "base", "trees", {}),
    "4 gru no record": ("net", "base", "gru", {}),
    "5 trees": ("trees", "record", "trees", {}),
    "6 gru": ("net", "record", "gru", {}),
    "7 local trees": ("local_trees", None, "trees", {}),
    "6 gru memory wiped": ("net", "record", "gru", {"use_memory": False}),
    "5 trees + session": ("trees", "record+session", "trees", {}),
    "5+ trees": ("trees", "plus", "trees_plus", {}),
    "6+ gru": ("net", "plus", "gru_plus", {}),
}
MIXED = {"mean 5 and 6": ("6 gru", "5 trees"), "mean 5+ and 6+": ("6+ gru", "5+ trees")}
OTHER_THRESHOLDS = ["3 trees no record", "5 trees", "6 gru", "5+ trees", "6+ gru"]
COMPARE = [("6 gru", "5 trees"), ("3 trees no record", "7 local trees"), ("5 trees", "3 trees no record"),
           ("6 gru", "4 gru no record"), ("6 gru", "6 gru memory wiped"), ("6 gru", "5 trees + session"),
           ("6+ gru", "5+ trees"), ("mean 5+ and 6+", "5+ trees"), ("mean 5+ and 6+", "6+ gru")]


def git(*words):
    return subprocess.run(["git", *words], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def users_of_round(folds, k, mode):
    """The users to fit on and the users to predict."""
    if mode == "test":
        predict = {u for u in folds if folds[u] == k}
        return set(folds) - predict, predict
    predict = {u for u in folds if folds[u] == (k + 1) % FOLDS}
    return {u for u in folds if folds[u] not in (k, (k + 1) % FOLDS)}, predict


def predict_round(k, mode, threshold_s, names, seeds):
    """Fits the models of one round. Returns a table with one row per pause of the predicted users."""
    import torch
    import simple_models as simple
    from features import Inputs, load_table
    from neural import fit_predict
    torch.set_num_threads(1)
    folds = json.loads((RESULTS / "folds.json").read_text())
    chosen = json.loads((RESULTS / "chosen_settings.json").read_text())
    fit, predict = users_of_round(folds, k, mode)
    table = load_table()
    table = table[table["user"].isin(fit | predict)].reset_index(drop=True)
    inputs = Inputs(table, fit, threshold_s)
    rows = table["user"].isin(predict).to_numpy()
    assert not (inputs.fit & rows).any()
    record = inputs.with_record(CAP)
    X = {"base": inputs.base, "record": record, "plus": inputs.plus(CAP),
         "record+session": np.column_stack([record, inputs.session_summary()])}
    out = table.loc[rows, ["user", "session", "round", "counted", "user_pos", "n_tools"]].copy()
    out["y"], out["fold"] = inputs.y[rows], k
    curves = {}  # training loss of every epoch
    for name in names:
        kind, *rest = MODELS[name]
        if not rest:
            p = simple.local_table(inputs, threshold_s) if kind == "local_table" else getattr(simple, kind)(inputs)
            out[f"{name}|0"] = p[rows]
            continue
        which, owner, fixed = rest
        settings = {**chosen[owner][str(k)]["settings"], **fixed}
        if kind == "trees":
            out[f"{name}|0"] = simple.trees(inputs, X[which], settings)[rows]
        elif kind == "local_trees":
            out[f"{name}|0"] = simple.local_trees(inputs, settings, sorted(predict))[rows]
        else:
            for seed in seeds:
                p, curve, _ = fit_predict(inputs, X[which], settings, seed, rows)
                out[f"{name}|{seed}"], curves[f"{name}|{seed}"] = p[rows], curve
    for name, (net, tree) in MIXED.items():
        for seed in seeds:
            if f"{net}|{seed}" in out and f"{tree}|0" in out:
                a, b = (np.log(p / (1 - p)) for p in (np.clip(out[c], 1e-6, 1 - 1e-6) for c in (f"{net}|{seed}", f"{tree}|0")))
                out[f"{name}|{seed}"] = 1 / (1 + np.exp(-(a + b) / 2))
    (SAVED / f"curves_{mode}_{threshold_s}s_round{k}.json").write_text(json.dumps(curves))
    return out


def predict_all(mode, threshold_s, names, seeds):
    target = SAVED / f"{mode}_{threshold_s}s.pkl"
    if mode == "test" and target.exists():
        return print(f"{target.name} is already there: kept", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(predict_round, range(FOLDS), [mode] * FOLDS, [threshold_s] * FOLDS, [names] * FOLDS, [seeds] * FOLDS))
    table = pd.concat(parts, ignore_index=True)
    table.to_pickle(target.with_suffix(".part"))
    target.with_suffix(".part").replace(target)  # so a crash never leaves half a file
    print(f"{mode}, {threshold_s} s: {len(table)} rows, {table['user'].nunique()} users", flush=True)


def runs_of(table, name):
    return [c for c in table.columns if c.startswith(name + "|")]


def names_in(table):
    return list(dict.fromkeys(c.split("|")[0] for c in table.columns if "|" in c))


def best_cutoff(y, p):
    """The cutoff with the highest F1. A pause is called long when p > cutoff. It lies halfway between two
    predicted values, so that a tiny change in a prediction does not flip many pauses at once."""
    from sklearn.metrics import precision_recall_curve
    precision, recall, cutoffs = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    best = cutoffs[np.argmax(f1[:-1])]
    lower = p[p < best]
    return float((best + lower.max()) / 2) if len(lower) else float(np.nextafter(best, 0))


def set_cutoffs():
    table = pd.read_pickle(SAVED / "validation_5s.pkl")
    table = table[table["counted"] == 1]
    cutoffs = {name: {str(k): best_cutoff(t["y"].to_numpy(), t[f"{name}|0"].to_numpy()) for k, t in table.groupby("fold")} for name in names_in(table)}
    (RESULTS / "cutoffs.json").write_text(json.dumps(cutoffs, indent=1) + "\n")


def average_precision(y, p):
    from scoring import pr_auc
    return pr_auc(y, p)


def scores_of(mode):
    """Everything the report needs, from the saved predictions only."""
    from scoring import BUCKETS, MIN_PAUSES
    cutoffs = json.loads((RESULTS / "cutoffs.json").read_text())
    result = {"mode": mode, "scores": {}, "comparisons": {}, "other_thresholds": {}}
    per_user_rows = []
    for threshold_s in (5, 10, 30):
        table = pd.read_pickle(SAVED / f"{mode}_{threshold_s}s.pkl")
        table = table[table["counted"] == 1].reset_index(drop=True)
        sizes = table.groupby("user").size()
        big = sorted(sizes[sizes >= MIN_PAUSES].index)
        tool = table["n_tools"].to_numpy() > 0
        position, y, users = table["user_pos"].to_numpy(), table["y"].to_numpy(), table["user"].to_numpy()
        parts = {"all": np.ones(len(table), bool), "after_tool": tool, "after_no_tool": ~tool}
        parts |= {b: (position >= low) & (position < high) for b, (low, high) in BUCKETS.items()}
        where = {(part, u): np.flatnonzero(rows & (users == u)) for part, rows in parts.items() for u in sizes.index}
        user_scores = {}  # (name, part) -> {user: PR-AUC, mean over seeds}
        for name in names_in(table):
            columns = [table[c].to_numpy() for c in runs_of(table, name)]
            cut = table["fold"].map(lambda k: cutoffs[name][str(k)]).to_numpy()
            for part, rows in parts.items():
                each = {u: np.mean([average_precision(y[where[part, u]], p[where[part, u]]) for p in columns])
                        for u in big if y[where[part, u]].sum() > 0}
                user_scores[name, part] = each
                entry = {"pauses": int(rows.sum()), "long_rate": float(y[rows].mean()), "users": len(each),
                         "user_pr_auc": float(np.mean(list(each.values()))),
                         "user_pr_auc_each_seed": [float(np.mean([average_precision(y[where[part, u]], p[where[part, u]]) for u in each])) for p in columns],
                         "pooled_pr_auc": float(np.mean([average_precision(y[rows], p[rows]) for p in columns]))}
                clipped = [np.clip(p[rows], 1e-3, 1 - 1e-3) for p in columns]
                entry["log_loss"] = float(np.mean([-np.mean(np.where(y[rows] == 1, np.log(p), np.log(1 - p))) for p in clipped]))
                if threshold_s == 5:
                    for label, limit in (("at_half", 0.5), ("at_cutoff", cut[rows])):
                        entry[label] = decisions(y[rows], [p[rows] > limit for p in columns])
                    per_user_rows += [{"model": name, "part": part, "user": u, "pr_auc": round(v, 6)} for u, v in each.items()]
                target = result["scores"] if threshold_s == 5 else result["other_thresholds"].setdefault(f"{threshold_s}s", {})
                target.setdefault(name, {})[part] = entry
        compared = result["comparisons"].setdefault(f"{threshold_s}s", {})
        for a, b in COMPARE:
            if (a, "all") in user_scores and (b, "all") in user_scores:
                entry = compared[f"{a} minus {b}"] = {part: compare_means(user_scores[a, part], user_scores[b, part]) for part in ("all", "after_tool")}
                if threshold_s == 5:
                    for part in ("first_50", "50_to_200"):
                        entry[part] = compare_pooled(table, y, [where[part, u] for u in sizes.index], a, b)
    folder = RESULTS / ("final" if mode == "test" else "rehearsal")
    folder.mkdir(exist_ok=True)
    (folder / "scores.json").write_text(json.dumps(result, indent=1) + "\n")
    pd.DataFrame(per_user_rows).to_csv(folder / "per_user.csv", index=False, lineterminator="\n")
    show(result)


def decisions(y, guesses):
    """Accuracy, precision, recall and F1, averaged over seeds, and the confusion matrix of seed 0."""
    out = []
    for g in guesses:
        tp, fp = int((g & (y == 1)).sum()), int((g & (y == 0)).sum())
        fn, tn = int((~g & (y == 1)).sum()), int((~g & (y == 0)).sum())
        out.append({"accuracy": (tp + tn) / len(y), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                    "f1": 2 * tp / max(2 * tp + fp + fn, 1), "tn_fp_fn_tp": [tn, fp, fn, tp]})
    return {**{m: float(np.mean([o[m] for o in out])) for m in ("accuracy", "precision", "recall", "f1")},
            "seed_0_tn_fp_fn_tp": out[0]["tn_fp_fn_tp"]}


def compare_means(a, b):
    """Mean difference per user, and its 95% interval when the users are drawn again 5,000 times."""
    d = np.array([a[u] - b[u] for u in a])
    random = np.random.default_rng(0)
    draws = d[random.integers(0, len(d), (5000, len(d)))].mean(1)
    return {"difference": float(d.mean()), "low": float(np.quantile(draws, 0.025)), "high": float(np.quantile(draws, 0.975)),
            "users": len(d), "users_better": int((d > 0).sum())}


def compare_pooled(table, y, rows_of_user, a, b):
    """The same for the PR-AUC of all users' pauses together."""
    def difference(rows):
        return (np.mean([average_precision(y[rows], table[c].to_numpy()[rows]) for c in runs_of(table, a)])
                - np.mean([average_precision(y[rows], table[c].to_numpy()[rows]) for c in runs_of(table, b)]))
    random = np.random.default_rng(0)
    n = len(rows_of_user)
    draws = [difference(np.concatenate([rows_of_user[i] for i in random.integers(0, n, n)])) for _ in range(1000)]
    return {"difference": float(difference(np.concatenate(rows_of_user))), "low": float(np.quantile(draws, 0.025)),
            "high": float(np.quantile(draws, 0.975)), "users": n}


def show(result):
    print(f"\n{result['mode'].upper()} USERS\n{'':22}{'user PR-AUC':>12}{'after tool':>12}{'first 50*':>11}{'F1 .5':>8}{'F1 cut':>8}{'acc .5':>8}{'acc cut':>8}   (*all users together)")
    for name, s in result["scores"].items():
        print(f"{name:22}{s['all']['user_pr_auc']:12.3f}{s['after_tool']['user_pr_auc']:12.3f}{s['first_50']['pooled_pr_auc']:11.3f}"
              f"{s['all']['at_half']['f1']:8.3f}{s['all']['at_cutoff']['f1']:8.3f}{s['all']['at_half']['accuracy']:8.3f}{s['all']['at_cutoff']['accuracy']:8.3f}")
    for limit, compared in result["comparisons"].items():
        for name, parts in compared.items():
            print(f"{limit:>4} {name:42}", "  ".join(f"{p} {c['difference']:+.4f} [{c['low']:+.4f}, {c['high']:+.4f}]" for p, c in parts.items()))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "scores" and sys.argv[2:] in (["test"], ["validation"]):
        return scores_of(sys.argv[2])
    if mode not in ("rehearse", "test"):
        raise SystemExit(__doc__)
    SAVED.mkdir(parents=True, exist_ok=True)
    if mode == "test":
        # RUNLOG.txt and results/final are written by the test itself, so they may differ after a crash.
        changed = git("status", "--porcelain", "src", "results", ":!results/RUNLOG.txt", ":!results/final")
        if all((SAVED / f"test_{t}s.pkl").exists() for t in (5, 10, 30)):
            raise SystemExit("The test is finished. Use: src/final.py scores test. A rerun is allowed only to fix a bug.")
        if changed:
            raise SystemExit("Commit the code, the settings and the cutoffs before opening the test users:\n" + changed)
        if not (RESULTS / "cutoffs.json").exists():
            raise SystemExit("Run the rehearsal first: it sets the cutoffs.")
        with open(RESULTS / "RUNLOG.txt", "a") as log:  # also after a crash, so every start is on record
            log.write(f"{datetime.now():%Y-%m-%d %H:%M}  Test started, commit {git('rev-parse', 'HEAD').strip()}\n")
    name = "test" if mode == "test" else "validation"
    predict_all(name, 5, list(MODELS), (0, 1, 2))
    if mode == "rehearse":
        set_cutoffs()
    for threshold_s in (10, 30):
        predict_all(name, threshold_s, OTHER_THRESHOLDS, (0,))
    scores_of(name)


if __name__ == "__main__":
    main()
