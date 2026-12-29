"""The one blind test: models trained on Claude users, scored on Codex, an agent with other tools.

Run from the project folder:  .venv/Scripts/python.exe src/codex.py dry      the same code on Claude validation users
                                                                            whose tools got new names; no Codex data
                              .venv/Scripts/python.exe src/codex.py test     THE TEST; works only once
                              .venv/Scripts/python.exe src/codex.py scores   scores from the saved predictions
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

import adapt
from adapt import FOLDS, RESULTS, ROOT, SEEDS, SHARE, WORKERS
from features import RATE_WEIGHT, RECORD_WEIGHT, TOP_TOOLS

SAVED = ROOT / "data" / "codex"
OUT = RESULTS / "codex"
NEW = "new:"  # put before the user id, so that one person's Claude and Codex pauses never mix


def data(k, mode):
    """The Claude users to train on, and the pauses of the new agent, in one table."""
    from features import Inputs, load_table
    from final import users_of_round
    folds = json.loads((RESULTS / "folds.json").read_text())
    claude = load_table()
    if mode == "dry":
        fit, predict = users_of_round(folds, k, "validation")
        new = claude[claude["user"].isin(predict)].copy()
        new["tool"] = np.where(new["tool"] == "NONE", "NONE", "renamed_" + new["tool"])
    else:
        fit, _ = users_of_round(folds, k, "test")
        new = pd.read_csv(ROOT / "data" / "codex_pauses.csv", keep_default_na=False)
        # A person who is also in the Claude data belongs to the one model that did not train on them.
        new = new[[folds.get(u, k) == k for u in new["user"]]]
    old = claude[claude["user"].isin(fit)]
    table = pd.concat([old, new.assign(user=NEW + new["user"])], ignore_index=True)
    inputs = Inputs(table, fit)
    rows = table["user"].str.startswith(NEW).to_numpy()
    assert not (inputs.fit & rows).any() and (inputs.fit | rows).all()
    return inputs, rows


def best_view(inputs, views):
    """A name in the model's list is used, any other name is hidden."""
    names = inputs.table["tool"].to_numpy()
    hide = (inputs.tool == TOP_TOOLS) & (names != "NONE")
    return np.where(hide, views.hidden[0], views.named[0]), np.where(hide[:, None], views.hidden[1], views.named[1])


def one_job(k, seed, kind, mode):
    import torch
    import simple_models as simple
    from adapt import CAP, Views, fit_trees, last_layer, logit, personal, standard, train_net, tree_predict
    torch.set_num_threads(1)
    inputs, rows = data(k, mode)
    views = Views(inputs)
    view = best_view(inputs, views)
    lam = json.loads((RESULTS / "adapt" / "rehearsal.json").read_text())["lambda"]
    settings = json.loads((RESULTS / "chosen_settings.json").read_text())["gru" if kind == "gru" else "trees"][str(k)]["settings"]
    old = inputs.tool, inputs.with_record(CAP)
    out = {}

    def add(name, z, w, lam):
        out[f"{name} fixed"] = personal(inputs, rows, z, w, None)[rows]
        out[f"{name} personal"] = personal(inputs, rows, z, w, lam)[rows]
        two = np.column_stack([z @ w, np.ones(len(z))])
        out[f"{name} scale and shift"] = personal(inputs, rows, two, np.array([1.0, 0.0]), lam)[rows]

    if kind == "gru":
        net, scale = train_net(inputs, old, old, 0, settings, seed)
        z, w = last_layer(net, scale, inputs, old, rows)
        out["gru unchanged"] = personal(inputs, rows, z, w, None)[rows]
        for how, share in (("normal", 0), ("hiding", SHARE)):
            add(f"gru {how}", *last_layer(*train_net(inputs, views.named, views.hidden, share, settings, seed), inputs, view, rows), lam["gru"])
    else:
        random = np.random.default_rng(1000)
        names = np.unique(inputs.table["session"])  # as in adapt.py; only the training sessions matter
        hide = inputs.table["session"].isin(names[random.random(len(names)) < SHARE]).to_numpy()
        mean, spread = standard(views.named[1], inputs.fit & inputs.counted)
        out["trees unchanged"] = tree_predict(fit_trees(inputs, old, old, hide & False, settings), old)[rows]
        for how, hidden in (("normal", hide & False), ("hiding", hide)):
            p = tree_predict(fit_trees(inputs, views.named, views.hidden, hidden, settings), view)
            z = np.column_stack([(view[1] - mean) / spread, logit(p), np.ones(len(p))])
            add(f"trees {how}", z, np.r_[np.zeros(view[1].shape[1]), 1.0, 0.0], lam["trees"])
        out["own record table"] = view[1][rows, adapt.RATE + 1].astype(float)
        out["7 local trees"] = simple.local_trees(inputs, settings, np.unique(inputs.users[rows]))[rows]
    t = inputs.table.loc[rows, ["user", "session", "round", "counted", "user_pos", "n_tools", "tool", "pause_ms"]].reset_index(drop=True)
    return pd.concat([t.assign(y=inputs.y[rows], fold=k), pd.DataFrame(out)], axis=1)


def file_of(mode, k, seed, kind):
    return SAVED / f"{mode}_round{k}_{kind}_seed{seed}.pkl"


def predict_all(mode):
    SAVED.mkdir(parents=True, exist_ok=True)
    jobs = [(k, 0, "trees") for k in range(FOLDS)] + [(k, seed, "gru") for seed in SEEDS for k in range(FOLDS)]
    if mode == "dry":
        jobs = [(k, 0, kind) for k in (0, 3) for kind in ("trees", "gru")]
    jobs = [j for j in jobs if not file_of(mode, *j).exists()]
    began = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        running = {pool.submit(one_job, *job, mode): job for job in jobs}
        for job in as_completed(running):
            target = file_of(mode, *running[job])
            job.result().to_pickle(target.with_suffix(".part"))
            target.with_suffix(".part").replace(target)
            print(f"{time.time() - began:5.0f} s  done: {target.stem}", flush=True)


def dry():
    """With new names for every tool, the test code must repeat the rehearsal with hidden names."""
    predict_all("dry")
    for k in (0, 3):
        for kind in ("gru", "trees"):
            new = pd.read_pickle(file_of("dry", k, 0, kind))
            old = pd.read_pickle(adapt.file_of(k, 0, kind))
            lam = json.loads((RESULTS / "adapt" / "rehearsal.json").read_text())["lambda"][kind]
            for name in [c for c in new.columns if c.startswith(kind)]:
                before = old[f"hidden/{name}" + ("" if name.endswith(("fixed", "unchanged")) else f"|{lam}")].to_numpy()
                print(f"round {k} {name:28} largest gap to the rehearsal {np.abs(new[name].to_numpy() - before).max():.1e}")


# ---------------------------------------------------------------- scores

MIN_LONG = 10  # a user counts in a part only with this many long pauses in it


def group_scores(pauses, name, columns, part):
    """User -> PR-AUC: the mean over seeds and, for people without Claude data, over the five models."""
    from scoring import MIN_PAUSES, pr_auc
    values = {}
    for column in columns:
        seen = {}
        for (user, fold), t in pauses[name.split()[0] if name.startswith(("gru", "trees")) else "trees", column].groupby(["user", "fold"]):
            use = part(t)
            if len(t) >= MIN_PAUSES and t["y"].to_numpy()[use].sum() >= MIN_LONG:
                seen.setdefault(user, []).append(pr_auc(t["y"].to_numpy()[use], t[name].to_numpy()[use]))
        for user, v in seen.items():
            values.setdefault(user, []).append(np.mean(v))
    return {u: float(np.mean(v)) for u, v in values.items()}


PARTS = {
    "all": lambda t: np.ones(len(t), bool),
    "after_tool": lambda t: t["n_tools"].to_numpy() > 0,
    "without_timer_pauses": lambda t: ~t["pause_ms"].between(4900, 5200).to_numpy(),
    "first_200": lambda t: t["user_pos"].to_numpy() < 200,
}


def cutoffs_from_rehearsal(names):
    """For each round, the F1 cutoff on Claude validation users with hidden names, seed 0."""
    from final import best_cutoff
    lam = json.loads((RESULTS / "adapt" / "rehearsal.json").read_text())["lambda"]
    local = json.loads((RESULTS / "cutoffs.json").read_text())["7 local trees"]  # it never uses names from other people
    result = {("7 local trees", k): local[str(k)] for k in range(FOLDS)}
    for k in range(FOLDS):
        inputs, rows = adapt.round_data(k)
        keep = inputs.counted[rows]
        for kind in ("gru", "trees"):
            old = pd.read_pickle(adapt.file_of(k, 0, kind))
            for name in names:
                if name.startswith(kind) or (kind == "trees" and name == "own record table"):
                    column = f"hidden/{name}" + (f"|{lam[kind]}" if name.endswith(("personal", "shift")) else "")
                    result[name, k] = best_cutoff(inputs.y[rows][keep], old[column].to_numpy()[keep])
    return result


def scores():
    from final import compare_means, decisions
    rehearsal = json.loads((RESULTS / "adapt" / "rehearsal.json").read_text())
    pauses = {}
    for kind, seeds in (("gru", SEEDS), ("trees", (0,))):
        for seed in seeds:
            t = pd.concat([pd.read_pickle(file_of("test", k, seed, kind)) for k in range(FOLDS)], ignore_index=True)
            pauses[kind, seed] = t[t["counted"] == 1].reset_index(drop=True)
    names = {kind: [c for c in pauses[kind, 0].columns if c.startswith(kind) or c in ("own record table", "7 local trees")] for kind in ("gru", "trees")}
    every = names["gru"] + names["trees"]
    cutoffs = cutoffs_from_rehearsal(every)
    claude = {NEW + u for u in json.loads((RESULTS / "folds.json").read_text())}
    sizes = pauses["trees", 0].drop_duplicates(["user", "session", "round"]).groupby("user").size().sort_values(ascending=False)
    result = {"note": "Codex, scored once", "lambda": rehearsal["lambda"], "scores": {}, "comparisons": {}}
    by_user = {}
    for name in every:
        kind = "gru" if name.startswith("gru") else "trees"
        seeds = SEEDS if kind == "gru" else (0,)
        entry = result["scores"][name] = {}
        for part, use in PARTS.items():
            by_user[name, part] = group_scores(pauses, name, seeds, use)
            entry[part] = float(np.mean(list(by_user[name, part].values())))
            entry[f"users_in_{part}"] = len(by_user[name, part])
        entry["users"] = by_user[name, "all"]
        # Each pause has weight 1, also for people who were scored by all five models.
        losses, chosen = [], []
        for seed in seeds:
            t = pauses[kind, seed]
            weight = 1 / t.groupby(["user", "session", "round"])["fold"].transform("size").to_numpy()
            p, y = t[name].to_numpy(), t["y"].to_numpy()
            losses.append(np.average(-np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-3, 1)), weights=weight))
            cut = np.array([cutoffs[name, k] for k in t["fold"]])
            for label, limit in (("at_half", 0.5), ("at_cutoff", cut)):
                g = p > limit
                tp, fp, fn, tn = (weight[g & (y == 1)].sum(), weight[g & (y == 0)].sum(), weight[~g & (y == 1)].sum(), weight[~g & (y == 0)].sum())
                chosen.append({"cut": label, "accuracy": (tp + tn) / weight.sum(), "precision": tp / max(tp + fp, 1e-9),
                               "recall": tp / max(tp + fn, 1e-9), "f1": 2 * tp / max(2 * tp + fp + fn, 1e-9)})
        entry["log_loss"] = float(np.mean(losses))
        for label, rows in pd.DataFrame(chosen).groupby("cut"):
            entry[label] = {m: float(v) for m, v in rows.drop(columns="cut").mean().items()}

    def compare(a, b):
        entry = {part: compare_means(by_user[a, part], by_user[b, part]) for part in PARTS}
        d = {u: by_user[a, "all"][u] - by_user[b, "all"][u] for u in by_user[a, "all"]}
        two = set(sizes.index[:2])
        entry["without_two_largest"] = compare_means({u: v for u, v in d.items() if u not in two}, dict.fromkeys(d, 0.0))
        for label, group in (("people_also_in_claude", claude & set(d)), ("people_only_in_codex", set(d) - claude)):
            entry[label] = {"users": len(group), "difference": float(np.mean([d[u] for u in group])) if group else None}
        return entry

    kept = json.loads((RESULTS / "adapt" / "decision.json").read_text())["kept"]  # for example "gru hiding personal"
    mine = kept.removeprefix("gru ")
    result["kept"] = kept
    pairs = [(kept, "gru normal fixed"), (kept, f"trees {mine}"), (kept, "7 local trees"), (kept, "own record table"), (kept, "gru unchanged"),
             ("gru hiding fixed", "gru normal fixed"), ("gru normal personal", "gru normal fixed"),
             ("gru hiding personal", "gru hiding fixed"), ("gru hiding personal", "gru normal personal")]
    for a, b in dict.fromkeys(p for p in pairs if p[0] != p[1]):
        result["comparisons"][f"{a} minus {b}"] = compare(a, b)
    OUT.mkdir(exist_ok=True)
    (OUT / "scores.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'':28}" + "".join(f"{c:>12}" for c in ("all", "after tool", "no timer", "first 200", "log loss", "F1 .5", "F1 cut")))
    for name, s in result["scores"].items():
        print(f"{name:28}" + "".join(f"{v:12.4f}" for v in (s["all"], s["after_tool"], s["without_timer_pauses"], s["first_200"], s["log_loss"], s["at_half"]["f1"], s["at_cutoff"]["f1"])))
    for name, c in result["comparisons"].items():
        print(f"{name:48}", "  ".join(f"{part} {v['difference']:+.4f}" + (f" [{v['low']:+.4f}, {v['high']:+.4f}]" if "low" in v else f" ({v['users']} users)") for part, v in c.items()))


def same_version():
    """Stops if saved predictions were made by other code, settings or data than the ones here now."""
    from final import git
    now = {what: git("rev-parse", f"HEAD:{what}").strip() for what in ("src", "results/adapt", "results/chosen_settings.json", "results/folds.json")}
    for table in ("pauses.csv", "codex_pauses.csv"):
        now[table] = hashlib.sha256((ROOT / "data" / table).read_bytes()).hexdigest()
    note = SAVED / "test_version.json"
    if list(SAVED.glob("test_*.pkl")) and (not note.exists() or json.loads(note.read_text()) != now):
        raise SystemExit("data/codex/test_*.pkl were made with other code, settings or data. Delete them first.")
    SAVED.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(now, indent=1) + "\n")


def test():
    from final import git
    changed = git("status", "--porcelain", "src", "results", ":!results/RUNLOG.txt", ":!results/codex")
    if changed:
        raise SystemExit("Commit the code, lambda and the decision before the test:\n" + changed)
    if not (RESULTS / "adapt" / "decision.json").exists():
        raise SystemExit("Write results/adapt/decision.json first: which method is kept.")
    if (OUT / "scores.json").exists():
        raise SystemExit("The test is finished. Use: src/codex.py scores. A rerun is allowed only to fix a bug.")
    same_version()
    with open(RESULTS / "RUNLOG.txt", "a") as log:
        log.write(f"{datetime.now():%Y-%m-%d %H:%M}  Codex test started, commit {git('rev-parse', 'HEAD').strip()}\n")
    predict_all("test")
    scores()


if __name__ == "__main__":
    steps = {"dry": dry, "test": test, "scores": scores}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
