"""A model that copes with tool names it has never seen, and learns from each new user.

Run from the project folder:  .venv/Scripts/python.exe src/adapt.py check      a few tests, about a minute
                              .venv/Scripts/python.exe src/adapt.py rehearse   train and predict, validation users
                              .venv/Scripts/python.exe src/adapt.py scores     choose lambda, compare, keep or kill
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"  # one thread per worker; must be set before torch and sklearn load
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import BASE_NAMES, RATE_WEIGHT, RECORD_WEIGHT, TOP_TOOLS, finished_pauses, user_record

ROOT = Path(__file__).resolve().parent.parent
RESULTS, SAVED = ROOT / "results", ROOT / "data" / "adapt"
FOLDS, WORKERS, CAP = 5, 4, 200
SHARE = 0.30                    # how much of the training data has its tool names hidden
LAMBDAS = (3, 10, 30, 100)      # a larger lambda means smaller corrections per user
SEEDS = (0, 1, 2)
RATE = len(BASE_NAMES)          # column of the rate from others; the next one is the user's own rate


# ---------------------------------------------------------------- inputs

def rate_of_group(inputs, group):
    """For each row: long rate among the fit users' pauses in `group`, without the row's own user."""
    fit = inputs.fit & inputs.counted
    result = np.zeros(len(inputs.y))
    for user in np.unique(inputs.users):
        others = fit & (inputs.users != user)
        g, some = inputs.y[others].mean(), others & group
        result[inputs.users == user] = (inputs.y[some].sum() + RATE_WEIGHT * g) / (some.sum() + RATE_WEIGHT)
    return result


def record_columns(inputs, rate, count, long):
    """The inputs of model 6, with the given rate from others and the given counts for the tool."""
    X = inputs.with_record(CAP)  # columns: base, rate from others, own rate, log count, own rate over all, log count of all
    X[:, RATE], X[:, RATE + 1] = rate, (long + RECORD_WEIGHT * rate) / (count + RECORD_WEIGHT)
    X[:, RATE + 2] = np.log1p(np.minimum(count, CAP))
    return X


class Views:
    """Three ways to look at the same pauses. Each is a pair: tool ids, inputs.
    named    the tool names are known; the user's counts use the real name
    hidden   no name is known: id "other", rate over all tool calls; the user's counts still use the real name
    unknown  what the unchanged model 6 sees when no name is in its list: every tool shares the id "other" """

    def __init__(self, inputs):
        names = inputs.table["tool"].to_numpy()
        no_tool = names == "NONE"
        raw = pd.factorize(names)[0]
        count, long = own_counts(inputs, raw)
        other = np.where(no_tool, inputs.tool, TOP_TOOLS)
        self.named = inputs.tool, record_columns(inputs, inputs.tool_rate, count, long)
        rate = np.where(no_tool, inputs.tool_rate, rate_of_group(inputs, ~no_tool))
        self.hidden = other, record_columns(inputs, rate, count, long)
        rate = np.where(no_tool, inputs.tool_rate, rate_of_group(inputs, inputs.tool == TOP_TOOLS))
        pooled = user_record(inputs.table, other, inputs.y)
        self.unknown = other, record_columns(inputs, rate, pooled[:, 0], pooled[:, 1])


def own_counts(inputs, raw):
    """This user's finished pauses with the same real tool name: how many, and how many were long."""
    start, end = inputs.table["start_ms"].to_numpy(), inputs.table["end_ms"].to_numpy()
    count, long = np.zeros(len(raw)), np.zeros(len(raw))
    for user in np.unique(inputs.users):
        rows = np.flatnonzero(inputs.users == user)
        order, done = finished_pauses(start[rows], end[rows], inputs.counted[rows])
        past, seen = {}, 0  # tool name -> [count, long count]
        for i, row in enumerate(rows):
            while seen < done[i]:
                j = rows[order[seen]]
                entry = past.setdefault(raw[j], [0, 0])
                entry[0], entry[1] = entry[0] + 1, entry[1] + inputs.y[j]
                seen += 1
            count[row], long[row] = past.get(raw[row], (0, 0))
    return count, long


def standard(X, use):
    """Mean and spread of the training rows. Every view is scaled with the same two numbers per column."""
    return X[use].mean(0), X[use].std(0) + 1e-6


# ---------------------------------------------------------------- training

def train_net(inputs, named, hidden, share, settings, seed):
    """The training loop of neural.fit_predict, but a share of the pieces is shown with hidden names.
    With share = 0 it gives the same network as neural.fit_predict."""
    import torch
    from torch import nn
    from neural import BATCH, DEFAULT, PIECE, PauseNet, batches, pieces
    s = {**DEFAULT, **settings}
    assert not s["user_weights"], "not needed for the chosen settings"
    torch.manual_seed(seed)
    random, hiding = np.random.default_rng(seed), np.random.default_rng(1000 + seed)
    use = inputs.fit & inputs.counted
    mean, spread = standard(named[1], use)
    views = [(torch.from_numpy(tool.astype(np.int64)), torch.from_numpy(((X - mean) / spread).astype(np.float32)))
             for tool, X in (named, hidden)]
    y = torch.from_numpy(inputs.y.astype(np.float32))
    net = PauseNet(named[1].shape[1], s["cell"], s["use_memory"], s["hidden"])
    optimiser = torch.optim.AdamW(net.parameters(), lr=s["lr"], weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, s["epochs"])
    training = [(rows, real & use[rows]) for rows, real in batches(pieces(inputs.table, inputs.fit, PIECE), BATCH)]
    training = [(rows, mask) for rows, mask in training if mask.any()]
    for _ in range(s["epochs"]):
        net.train()
        for i in random.permutation(len(training)):
            rows, mask = training[i]
            hide = torch.from_numpy(hiding.random(len(rows)) < share)  # one draw per piece
            tool = torch.where(hide[:, None], views[1][0][rows], views[0][0][rows])
            X = torch.where(hide[:, None, None], views[1][1][rows], views[0][1][rows])
            mask = torch.from_numpy(mask)
            loss = nn.functional.binary_cross_entropy_with_logits(net(tool, X)[mask], y[rows][mask])
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
        schedule.step()
    return net, (mean, spread)


def last_layer(net, scale, inputs, view, rows_wanted):
    """What goes into the last layer (64 numbers and a 1) for every wanted row, and that layer's weights."""
    import torch
    from neural import PIECE, batches, pieces
    tool = torch.from_numpy(view[0].astype(np.int64))
    X = torch.from_numpy(((view[1] - scale[0]) / scale[1]).astype(np.float32))
    caught = []
    hook = net.head[3].register_forward_pre_hook(lambda layer, given: caught.append(given[0].numpy()))
    z = np.ones((len(inputs.y), net.head[3].in_features + 1))
    net.eval()
    with torch.no_grad():
        for rows, real in batches(pieces(inputs.table, rows_wanted, PIECE), 64):
            net(tool[rows], X[rows])
            z[rows[real], :-1] = caught.pop()[real]
    hook.remove()
    w = np.r_[net.head[3].weight.detach().numpy()[0], net.head[3].bias.detach().numpy()]
    return z, w.astype(float)


# ---------------------------------------------------------------- the personal last layer

def sigmoid(a):
    return 1 / (1 + np.exp(-np.clip(a, -30, 30)))


def personal(inputs, rows_wanted, z, w_start, lam):
    """Predicts each wanted row with the user's own copy of the last layer. A finished pause corrects the
    copy before the next prediction, in the order in which pauses really ended. lam = None: no correction."""
    if lam is None:
        return sigmoid(z @ w_start)
    p = np.full(len(z), np.nan)
    start, end = inputs.table["start_ms"].to_numpy(), inputs.table["end_ms"].to_numpy()
    for user in np.unique(inputs.users[rows_wanted]):
        rows = np.flatnonzero(inputs.users == user)
        order, done = finished_pauses(start[rows], end[rows], inputs.counted[rows])
        w, P, seen = w_start.copy(), np.eye(len(w_start)) / lam, 0  # P: how unsure we still are about each weight
        for i, row in enumerate(rows):
            while seen < done[i]:
                j = rows[order[seen]]
                guess = sigmoid(w @ z[j])
                r = max(guess * (1 - guess), 1e-4)
                v = P @ z[j]
                d = 1 + r * (z[j] @ v)
                w += v * (inputs.y[j] - guess) / d
                P -= np.outer(v, v) * (r / d)
                seen += 1
            p[row] = sigmoid(w @ z[row])
    return p


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def with_all_lambdas(out, name, inputs, rows, z, w):
    """The fixed prediction, the personal one for every lambda, and a personal scale and shift only."""
    out[f"{name} fixed"] = personal(inputs, rows, z, w, None)[rows]
    two, start = np.column_stack([z @ w, np.ones(len(z))]), np.array([1.0, 0.0])
    for lam in LAMBDAS:
        out[f"{name} personal|{lam}"] = personal(inputs, rows, z, w, lam)[rows]
        out[f"{name} scale and shift|{lam}"] = personal(inputs, rows, two, start, lam)[rows]


# ---------------------------------------------------------------- the rehearsal

def round_data(k):
    from features import Inputs, load_table
    from final import users_of_round
    folds = json.loads((RESULTS / "folds.json").read_text())
    fit, predict = users_of_round(folds, k, "validation")
    table = load_table()
    table = table[table["user"].isin(fit | predict)].reset_index(drop=True)
    inputs = Inputs(table, fit)
    rows = table["user"].isin(predict).to_numpy()
    assert not (inputs.fit & rows).any()
    return inputs, rows


def one_job(k, seed, kind):
    """One seed of the GRU, or the trees, for one round. Returns one column per model."""
    import torch
    torch.set_num_threads(1)
    inputs, rows = round_data(k)
    views = Views(inputs)
    chosen = json.loads((RESULTS / "chosen_settings.json").read_text())
    old = inputs.tool, inputs.with_record(CAP)
    situations = {"known": (old, views.named), "hidden": (views.unknown, views.hidden)}
    out = {}
    if kind == "gru":
        settings = chosen["gru"][str(k)]["settings"]
        trained = {"unchanged": train_net(inputs, old, old, 0, settings, seed),
                   "normal": train_net(inputs, views.named, views.hidden, 0, settings, seed),
                   "hiding": train_net(inputs, views.named, views.hidden, SHARE, settings, seed)}
        for where, (old_view, view) in situations.items():
            z, w = last_layer(*trained["unchanged"], inputs, old_view, rows)
            out[f"{where}/gru unchanged"] = personal(inputs, rows, z, w, None)[rows]
            for how in ("normal", "hiding"):
                with_all_lambdas(out, f"{where}/gru {how}", inputs, rows, *last_layer(*trained[how], inputs, view, rows))
    else:
        settings = chosen["trees"][str(k)]["settings"]
        random = np.random.default_rng(1000)
        names = np.unique(inputs.table["session"])
        hide = inputs.table["session"].isin(names[random.random(len(names)) < SHARE]).to_numpy()
        trained = {"unchanged": fit_trees(inputs, old, old, hide & False, settings),
                   "normal": fit_trees(inputs, views.named, views.hidden, hide & False, settings),
                   "hiding": fit_trees(inputs, views.named, views.hidden, hide, settings)}
        mean, spread = standard(views.named[1], inputs.fit & inputs.counted)
        for where, (old_view, view) in situations.items():
            out[f"{where}/trees unchanged"] = tree_predict(trained["unchanged"], old_view)[rows]
            for how in ("normal", "hiding"):
                p = tree_predict(trained[how], view)
                z = np.column_stack([(view[1] - mean) / spread, logit(p), np.ones(len(p))])
                with_all_lambdas(out, f"{where}/trees {how}", inputs, rows, z, np.r_[np.zeros(view[1].shape[1]), 1.0, 0.0])
            out[f"{where}/own record table"] = view[1][rows, RATE + 1].astype(float)
    return pd.DataFrame(out)


def fit_trees(inputs, named, hidden, hide, settings):
    from simple_models import new_trees
    fit = inputs.fit & inputs.counted
    Z = np.where(hide[:, None], np.column_stack(hidden), np.column_stack(named))
    return new_trees(settings).fit(Z[fit], inputs.y[fit])


def tree_predict(trees, view):
    return trees.predict_proba(np.column_stack(view))[:, 1]


def rehearse():
    SAVED.mkdir(parents=True, exist_ok=True)
    jobs = [(k, seed, "gru") for seed in SEEDS for k in range(FOLDS)] + [(k, 0, "trees") for k in range(FOLDS)]
    jobs = [j for j in jobs if not file_of(*j).exists()]
    began = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        running = {pool.submit(one_job, *job): job for job in jobs}
        for job in as_completed(running):
            job.result().to_pickle(file_of(*running[job]))
            print(f"{time.time() - began:5.0f} s  done: round {running[job][0]}, seed {running[job][1]}, {running[job][2]}", flush=True)


def file_of(k, seed, kind):
    return SAVED / f"validation_round{k}_{kind}_seed{seed}.pkl"


# ---------------------------------------------------------------- scores

def user_scores(table, p, part):
    """User -> PR-AUC, for the users with at least 200 counted pauses."""
    from scoring import MIN_PAUSES, pr_auc
    result = {}
    for user, rows in table.groupby("user").indices.items():
        use = rows[part[rows]]
        if len(rows) >= MIN_PAUSES and table["y"].to_numpy()[use].sum() > 0:
            result[user] = pr_auc(table["y"].to_numpy()[use], p[use])
    return result


def load_predictions():
    """The counted pauses of all rounds, and name -> one array of predictions per seed."""
    tables, parts = [], []
    for k in range(FOLDS):
        inputs, rows = round_data(k)
        t = inputs.table.loc[rows, ["user", "session", "round", "counted", "user_pos", "n_tools"]].reset_index(drop=True)
        tables.append(t.assign(y=inputs.y[rows], fold=k))
        seeds = {s: pd.read_pickle(file_of(k, s, "gru")) for s in SEEDS}
        columns = {(c, s): seeds[s][c] for s in SEEDS for c in seeds[s]}
        trees = pd.read_pickle(file_of(k, 0, "trees"))
        parts.append(pd.DataFrame({**columns, **{(c, 0): trees[c] for c in trees}}))
        assert len(parts[-1]) == len(t)
    table, all_columns = pd.concat(tables, ignore_index=True), pd.concat(parts, ignore_index=True)
    old = pd.read_pickle(ROOT / "data" / "final" / "validation_5s.pkl")  # model 7 uses no names from other users
    old = table.merge(old[["session", "round", "7 local trees|0"]], on=["session", "round"], how="left", validate="one_to_one")
    for where in ("known", "hidden"):
        all_columns[(f"{where}/7 local trees", 0)] = old["7 local trees|0"]
    keep = table["counted"].to_numpy() == 1
    assert not all_columns[keep].isna().any().any()
    runs = {}
    for name, seed in all_columns:
        runs.setdefault(name, []).append(all_columns.loc[keep, [(name, seed)]].to_numpy()[:, 0])
    return table[keep].reset_index(drop=True), runs


def scores():
    from final import compare_means
    from scoring import BUCKETS, pr_auc
    table, runs = load_predictions()
    every, tool = np.ones(len(table), bool), table["n_tools"].to_numpy() > 0
    first = table["user_pos"].to_numpy() < 50
    bar = float(np.mean(list(json.loads((RESULTS / "noise_bar.json").read_text()).values())))
    result = {"note": "Claude validation users, a rehearsal, not blind", "noise_bar": bar, "lambda": {}, "lambda_scores": {},
              "scores": {}, "comparisons": {}}
    chosen = {}
    for family in ("gru", "trees"):
        tried = {lam: float(np.mean(list(user_scores(table, runs[f"hidden/{family} hiding personal|{lam}"][0], every).values()))) for lam in LAMBDAS}
        result["lambda_scores"][family], chosen[family] = tried, max(LAMBDAS, key=lambda lam: (tried[lam], -lam))
    result["lambda"] = chosen
    kept = {}  # drop the columns of the lambdas that were not chosen
    for name, columns in runs.items():
        base, _, lam = name.partition("|")
        if not lam or int(lam) == chosen["gru" if "/gru" in name else "trees"]:
            kept[base] = columns
    by_user = {}
    for name, columns in kept.items():
        entry = result["scores"][name] = {}
        for part, rows in (("all", every), ("after_tool", tool)):
            each = [user_scores(table, p, rows) for p in columns]
            by_user[name, part] = {u: float(np.mean([e[u] for e in each])) for u in each[0]}
            entry[part] = float(np.mean(list(by_user[name, part].values())))
        entry["first_50_pooled"] = float(np.mean([pr_auc(table["y"].to_numpy()[first], p[first]) for p in columns]))
        entry["by_position_pooled"] = {}
        for bucket, (low, high) in BUCKETS.items():
            rows = table["user_pos"].between(low, high - 1).to_numpy()
            entry["by_position_pooled"][bucket] = float(np.mean([pr_auc(table["y"].to_numpy()[rows], p[rows]) for p in columns]))
        entry["log_loss"] = float(np.mean([-np.mean(np.log(np.clip(np.where(table["y"] == 1, p, 1 - p), 1e-3, 1))) for p in columns]))

    fold_of = table.groupby("user")["fold"].first()

    def compare(a, b):
        entry = {part: compare_means(by_user[a, part], by_user[b, part]) for part in ("all", "after_tool")}
        gains = pd.Series({u: by_user[a, "all"][u] - by_user[b, "all"][u] for u in by_user[a, "all"]})
        rounds = gains.groupby(fold_of).mean()
        entry["rounds_better"] = int((rounds > 0).sum())
        entry["keep"] = bool(entry["all"]["difference"] > bar and entry["rounds_better"] >= 4)
        return entry

    for where in ("hidden", "known"):
        for f in ("gru", "trees"):
            full = f"{where}/{f} hiding personal"
            for other in (f"{f} normal fixed", f"{f} unchanged", f"{f} hiding fixed", f"{f} normal personal", f"{f} hiding scale and shift"):
                result["comparisons"][f"{full} minus {other}"] = compare(full, f"{where}/{other}")
            result["comparisons"][f"{where}/{f} hiding fixed minus {f} normal fixed"] = compare(f"{where}/{f} hiding fixed", f"{where}/{f} normal fixed")
            result["comparisons"][f"{where}/{f} normal fixed minus {f} unchanged"] = compare(f"{where}/{f} normal fixed", f"{where}/{f} unchanged")
            result["comparisons"][f"{where}/{f} normal personal minus {f} unchanged"] = compare(f"{where}/{f} normal personal", f"{where}/{f} unchanged")
        for other in ("trees hiding personal", "7 local trees", "own record table"):
            result["comparisons"][f"{where}/gru hiding personal minus {other}"] = compare(f"{where}/gru hiding personal", f"{where}/{other}")
    (RESULTS / "adapt").mkdir(exist_ok=True)
    (RESULTS / "adapt" / "rehearsal.json").write_text(json.dumps(result, indent=1) + "\n")
    show(result)
    decide(result)


def decide(result):
    """The keep-or-kill rule, applied to the GRU by the program."""
    c, bar = result["comparisons"], result["noise_bar"]
    hiding = c["hidden/gru hiding personal minus gru normal personal"]["keep"]
    personal_layer = c["hidden/gru hiding personal minus gru hiding fixed"]["keep"]
    kept = f"gru {'hiding' if hiding else 'normal'} {'personal' if personal_layer else 'fixed'}"
    by_name = lambda where: result["scores"][f"{where}/{kept}"]["all"] - result["scores"][f"{where}/gru normal fixed"]["all"]
    gain, cost = by_name("hidden"), by_name("known")
    if kept == "gru hiding personal":
        beats = c["hidden/gru hiding personal minus gru normal fixed"]["keep"]
    else:
        beats = gain > bar
    decision = {"kept": kept, "hidden_names_in_training_kept": hiding, "personal_layer_kept": personal_layer,
                "gain_over_main_rival_with_hidden_names": gain, "beats_main_rival": bool(beats),
                "change_with_known_names": cost, "no_loss_with_known_names": bool(cost > -bar), "lambda": result["lambda"]}
    (RESULTS / "adapt" / "decision.json").write_text(json.dumps(decision, indent=1) + "\n")
    print(json.dumps(decision, indent=1))
    lines = ["# The method for tools that were never seen: every version tried", "",
             "Written by `src/adapt.py scores`. Claude validation users, so this is a rehearsal and not blind.",
             f"Noise bar {bar:.4f}. Lambda: {result['lambda']}. Mean of seeds 0, 1, 2 (trees: one run).", "",
             "| Tool names / model | PR-AUC per user | After tool | First 50 (pooled) | Loss |", "|---|---|---|---|---|"]
    lines += [f"| {n} | {s['all']:.4f} | {s['after_tool']:.4f} | {s['first_50_pooled']:.4f} | {s['log_loss']:.4f} |" for n, s in sorted(result["scores"].items())]
    lines += ["", "## Comparisons", "", "Keep = gain above the noise bar and better in at least 4 of 5 rounds.", "",
              "| Comparison | Difference | 95% interval | Users better | Rounds better | Rule |", "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {e['all']['difference']:+.4f} | [{e['all']['low']:+.4f}, {e['all']['high']:+.4f}] | {e['all']['users_better']}/{e['all']['users']} | {e['rounds_better']}/5 | {'KEEP' if e['keep'] else 'KILL'} |" for n, e in c.items()]
    lines += ["", "Lambda values tried (names hidden, seed 0): " + "; ".join(f"{f}: " + ", ".join(f"{l} -> {v:.4f}" for l, v in tried.items()) for f, tried in result["lambda_scores"].items())]
    (RESULTS / "adapt" / "MODEL_LOG.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def show(result):
    print(f"noise bar {result['noise_bar']:.4f}   lambda {result['lambda']}   tried {result['lambda_scores']}\n")
    print(f"{'':36}{'user PR-AUC':>12}{'after tool':>12}{'first 50*':>11}{'log loss':>10}")
    for name, s in sorted(result["scores"].items()):
        print(f"{name:36}{s['all']:12.4f}{s['after_tool']:12.4f}{s['first_50_pooled']:11.4f}{s['log_loss']:10.4f}")
    print()
    for name, c in result["comparisons"].items():
        a, t = c["all"], c["after_tool"]
        print(f"{name:66}{a['difference']:+.4f} [{a['low']:+.4f}, {a['high']:+.4f}] {a['users_better']}/{a['users']} users, "
              f"{c['rounds_better']}/5 rounds, {'KEEP' if c['keep'] else 'no  '}  tool {t['difference']:+.4f} [{t['low']:+.4f}, {t['high']:+.4f}]")


# ---------------------------------------------------------------- tests

def check():
    """Tests that would catch a mistake in the inputs, the training loop or the update."""
    import torch
    from neural import fit_predict
    torch.set_num_threads(1)
    inputs, rows = round_data(0)
    views, old = Views(inputs), inputs.with_record(CAP)
    names = inputs.table["tool"].to_numpy()

    known = inputs.tool < TOP_TOOLS
    assert np.array_equal(views.named[1][known], old[known])
    print("ok  named view = model 6 inputs for all tools in the top 40")
    assert (views.hidden[0][names != "NONE"] == TOP_TOOLS).all() and np.array_equal(views.hidden[1][names == "NONE"], views.named[1][names == "NONE"])
    assert len(np.unique(views.hidden[1][rows & (names != "NONE"), RATE])) == 1
    print("ok  hidden view: every tool has the same id and rate; 'no tool' is unchanged")
    other = rows & (inputs.tool == TOP_TOOLS)
    assert np.allclose(views.unknown[1][other, RATE], old[other, RATE], atol=1e-6)
    print("ok  unknown view gives the 'other' rate that model 6 already uses")

    quick = {"epochs": 1}
    p, _, _ = fit_predict(inputs, old, quick, 0, rows)
    pair = inputs.tool, old
    net, scale = train_net(inputs, pair, pair, 0, quick, 0)
    z, w = last_layer(net, scale, inputs, pair, rows)
    mine = personal(inputs, rows, z, w, None)
    print(f"ok  same network as neural.fit_predict: largest gap {np.abs(mine[rows] - p[rows]).max():.1e}")
    assert np.abs(mine[rows] - p[rows]).max() < 1e-4

    almost = personal(inputs, rows, z, w, 1e9)
    assert np.abs(almost[rows] - mine[rows]).max() < 1e-3
    print("ok  a huge lambda gives the fixed predictions")

    user = inputs.table.loc[rows & inputs.counted, "user"].value_counts().index[-2]
    mask = inputs.users == user
    before = personal(inputs, mask, z, w, 10)
    late = np.flatnonzero(mask)[int(mask.sum() * 0.6)]
    cut = inputs.table["start_ms"].to_numpy()[late]
    flipped = inputs.y.copy()
    change = mask & (inputs.table["end_ms"].to_numpy() > cut)
    inputs.y = np.where(change, 1 - inputs.y, inputs.y)
    after = personal(inputs, mask, z, w, 10)
    inputs.y = flipped
    early = mask & (inputs.table["start_ms"].to_numpy() <= cut)
    assert np.array_equal(before[early], after[early]) and not np.array_equal(before[mask], after[mask])
    print(f"ok  flipping {change.sum()} labels that were not known yet changes no earlier prediction ({early.sum()} rows)")


if __name__ == "__main__":
    steps = {"check": check, "rehearse": rehearse, "scores": scores}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
