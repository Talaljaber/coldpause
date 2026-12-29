"""Chooses settings on VALIDATION users only. Never touches a test user.

Run from the project folder:  .venv/Scripts/python.exe src/tune.py defaults
                              .venv/Scripts/python.exe src/tune.py tune gru trees gru_plus trees_plus
Writes results/validation_log.csv, results/noise_bar.json, results/loss_curves.json, results/chosen_settings.json
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"  # one thread per worker; must be set before torch and sklearn load
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CAP = 200        # counts in the user record above this look the same
WORKERS = 4      # half of this laptop's 8 logical processors
FOLDS = 5

FIXED = {"gru": {}, "gru_no_memory": {"use_memory": False}, "lstm": {"cell": "lstm"}, "trees": {},
         "gru_plus": {}, "trees_plus": {}}
STAGES = {
    "neural": [[{"lr": 0.0005}, {"lr": 0.001}, {"lr": 0.005}], [{"epochs": 16}], [{"hidden": 32}, {"hidden": 128}],
               [{"user_weights": True}]],
    "trees": [[{"max_iter": 50}, {"max_iter": 200}, {"max_iter": 400}], [{"learning_rate": 0.05}],
              [{"max_leaf_nodes": 15}, {"max_leaf_nodes": 63}], [{"user_weights": True}]],
}


def load_round(k):
    from validate import validation_rounds
    _, inputs, rows = next(validation_rounds(rounds=[k]))
    return inputs, rows


def one_run(model, settings, seed, inputs, rows, X):
    """Trains one model and scores it on the validation users. Returns everything the log needs."""
    import torch
    from neural import fit_predict
    from scoring import score_all
    from simple_models import trees
    torch.set_num_threads(1)
    began, curve = time.time(), None
    if model.startswith("trees"):
        p = trees(inputs, X, settings)
    else:
        p, curve, _ = fit_predict(inputs, X, settings, seed, rows)
    result = score_all(inputs.table[rows], inputs.y[rows], p[rows])
    return {"settings": settings, "seed": seed, "seconds": time.time() - began, "result": result, "curve": curve, "p": p[rows]}


def goal(run):
    return run["result"]["all"]["user_pr_auc"]


def defaults_for_round(k):
    """Every model once with default settings. The GRU with the user record three times, for the noise bar."""
    inputs, rows = load_round(k)
    record, summary = inputs.with_record(CAP), inputs.session_summary()
    jobs = [("gru", record, s) for s in (0, 1, 2)] + [("gru_no_record", inputs.base, 0), ("gru_no_memory", record, 0),
            ("lstm", record, 0), ("trees", record, 0), ("trees_no_record", inputs.base, 0),
            ("trees_with_summary", np.column_stack([record, summary]), 0)]
    return [(model, k, one_run(model, FIXED.get(model, {}), seed, inputs, rows, X)) for model, X, seed in jobs]


def pick(best, tried, bar):
    winner = max(tried, key=goal)  # the first of equals, and stages list the smaller value first
    return winner if goal(winner) > goal(best) + bar else best


def tune_round(model, k, bar):
    """One stage at a time. The best new setting of a stage is kept only if it wins by more than the noise bar."""
    inputs, rows = load_round(k)
    X = inputs.plus(CAP) if model.endswith("_plus") else inputs.with_record(CAP)
    best = one_run(model, FIXED[model], 0, inputs, rows, X)
    runs = [best]
    for stage in STAGES["trees" if model.startswith("trees") else "neural"]:
        tried = [one_run(model, {**best["settings"], **change}, 0, inputs, rows, X) for change in stage]
        runs += tried
        best = pick(best, tried, bar)
    np.save(ROOT / "data" / "predictions" / f"{model}_tuned_round{k}.npy", best["p"])
    return model, k, runs, best


def load(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else {}


def save(name, data):
    (RESULTS / name).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def run_defaults():
    from validate import write_log
    curves, scores = load("loss_curves.json"), {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for job in as_completed([pool.submit(defaults_for_round, k) for k in range(FOLDS)]):
            for model, k, run in job.result():
                write_log(model, run["settings"], k, run["result"], run["seconds"], run["seed"])
                scores.setdefault(model, {}).setdefault(k, []).append(run["result"])
                if run["curve"]:
                    curves[f"{model} round {k} seed {run['seed']}"] = run["curve"]
            print(f"round {k} done", flush=True)
    save("loss_curves.json", curves)
    main_score = {k: [r["all"]["user_pr_auc"] for r in runs] for k, runs in scores["gru"].items()}
    save("noise_bar.json", {str(k): max(v) - min(v) for k, v in main_score.items()})
    print("noise bars", {k: round(max(v) - min(v), 4) for k, v in sorted(main_score.items())})
    parts = ["all", "after_tool", "after_no_tool", "first_50", "50_to_200", "200_to_1000", "over_1000"]
    print(" " * 20, *[p.rjust(13) for p in parts])
    for model, rounds in scores.items():
        print(model.ljust(20), *[f"{np.mean([np.mean([r[p]['user_pr_auc'] for r in rounds[k]]) for k in rounds]):13.3f}" for p in parts])


def run_tuning(models):
    from validate import write_log
    chosen = load("chosen_settings.json")
    bar = float(np.mean(list(load("noise_bar.json").values())))
    todo = [(m, k) for m in models for k in range(FOLDS) if str(k) not in chosen.get(m, {})]
    with ProcessPoolExecutor(WORKERS) as pool:
        for job in as_completed([pool.submit(tune_round, m, k, bar) for m, k in todo]):
            model, k, runs, best = job.result()
            for run in runs:
                write_log(f"{model} (tuning)", run["settings"], k, run["result"], run["seconds"], run["seed"])
            write_log(f"{model}_tuned", best["settings"], k, best["result"], best["seconds"], 0)
            chosen.setdefault(model, {})[str(k)] = {"settings": best["settings"], "default": goal(runs[0]), "chosen": goal(best),
                                                    "best_seen": max(map(goal, runs)), "runs": len(runs)}
            save("chosen_settings.json", chosen)
            print(f"{model} round {k}: default {goal(runs[0]):.4f} -> {goal(best):.4f} {best['settings']}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["defaults"]:
        run_defaults()
    elif sys.argv[1:2] == ["tune"] and set(sys.argv[2:]) <= set(FIXED) and sys.argv[2:]:
        run_tuning(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
