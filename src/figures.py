"""Draws every figure of the report, from saved files only.

Run from the project folder:  .venv/Scripts/python.exe src/figures.py validation   -> figures/validation/
                              .venv/Scripts/python.exe src/figures.py test         -> figures/
                              .venv/Scripts/python.exe src/figures.py adapt        -> figures/ (figure 10)
                              .venv/Scripts/python.exe src/figures.py codex        -> figures/ (figure 11)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw into files, open no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9a9a9a"
LONG_NAMES = {
    "0 tool or not": "0  Tool called or not", "1 local table": "1  This user's table, starts empty", "2 tool table": "2  Tool table from other users",
    "3 trees no record": "3  Trees", "4 gru no record": "4  GRU", "5 trees": "5  Trees + user record", "6 gru": "6  GRU + user record",
    "7 local trees": "7  Trees, this user's data only", "6 gru memory wiped": "6  GRU + user record, memory wiped",
    "5 trees + session": "5  Trees + user record + session summary", "5+ trees": "5+ Trees, richer inputs", "6+ gru": "6+ GRU, richer inputs",
    "mean 5 and 6": "Mean of 5 and 6", "mean 5+ and 6+": "Mean of 5+ and 6+"}
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left", "lines.linewidth": 2,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white", "xtick.major.size": 0, "ytick.major.size": 0})


def load(path):
    return json.loads((RESULTS / path).read_text())


def color_of(name):
    if name.startswith("mean"):
        return AQUA
    return BLUE if "gru" in name else ORANGE if "trees" in name else GRAY


def network(save):
    """The GRU network, drawn as boxes. Sizes are read from the network itself."""
    from features import BASE_NAMES, RECORD_NAMES, TOP_TOOLS
    from neural import PauseNet
    numbers = len(BASE_NAMES) + len(RECORD_NAMES)
    net = PauseNet(numbers, "gru", True, 64)
    assert net.memory.input_size == 16 + numbers and net.head[0].in_features == 64 + 16 + numbers
    size = lambda part: f"{sum(p.numel() for p in part.parameters()):,}"
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.set(xlim=(0, 100), ylim=(0, 46))
    ax.axis("off")

    def box(x, y, w, h, title, note, fill, ink=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec="none"))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", weight="semibold", color=ink)
        ax.text(x + w / 2, y + h * 0.29, note, ha="center", va="center", fontsize=8.5, color=ink)

    def arrow(a, b, color=SOFT, bend=0.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.5, color=color, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={bend}"))

    pale = "#eef0f3"
    box(0, 30, 17, 9, "Last tool", f"one of {TOP_TOOLS + 1} ids", pale)
    box(0, 11, 17, 11, f"{numbers} numbers", f"{len(BASE_NAMES)} about the session\n{len(RECORD_NAMES)} about this user", pale)
    box(22, 30, 15, 9, "Embedding", f"id → 16 numbers\n{size(net.tool)} weights", "#cce3fd")
    box(42, 18, 11, 11, "Join", f"{16 + numbers} numbers", pale)
    box(58, 16, 16, 15, "GRU", f"64 memory cells\n{size(net.memory)} weights", BLUE, "white")
    box(79, 16, 14, 15, "Head", f"64 → ReLU →\ndropout → 1\n{size(net.head)} weights", "#cce3fd")
    arrow((17, 34.5), (22, 34.5)), arrow((37, 34.5), (44, 29.3)), arrow((17, 16.5), (42, 22))
    arrow((53, 23.5), (58, 23.5)), arrow((74, 23.5), (79, 23.5)), arrow((93, 23.5), (97, 23.5))
    ax.text(97.8, 23.5, "chance of\na pause\nover 5 s", va="center", fontsize=9)
    arrow((70, 31.3), (62, 31.3), BLUE, 1.1)
    ax.text(66, 38.5, "memory carried to the next pause", ha="center", fontsize=9)
    ax.plot([47.5, 47.5, 86], [17.7, 9, 9], color=SOFT, lw=1.5)
    arrow((86, 9), (86, 15.8))
    ax.text(66.5, 5.8, "the same inputs also go straight to the head", ha="center", fontsize=9, color=SOFT)
    ax.set_title(f"The network of model 6: {size(net)} learned weights")
    save(fig, "network")


def pauses(save):
    table = pd.read_csv(ROOT / "data" / "pauses.csv", keep_default_na=False)
    table = table[table["counted"] == 1]
    seconds = np.maximum(table["pause_ms"] / 1000, 0.01)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=(1.25, 1))
    edges = np.logspace(-2, np.log10(seconds.max()), 50)
    a.hist(seconds, edges, color=BLUE, rwidth=0.9)
    a.set_xscale("log")
    a.axvline(5, color=SOFT, lw=1.5, ls=(0, (4, 2.7)))
    a.text(6.5, a.get_ylim()[1] * 0.93, f"longer than 5 s: {(table['pause_ms'] > 5000).mean():.1%}", color=INK)
    a.set_xticks([0.01, 0.1, 1, 10, 100, 1000, 10000], ["≤0.01", "0.1", "1", "10", "100", "1,000", "10,000"])
    a.set(title=f"Length of {len(table):,} pauses", xlabel="seconds (log scale)", ylabel="pauses")
    a.minorticks_off()
    a.yaxis.set_major_formatter("{x:,.0f}")
    a.grid(axis="x", visible=False)
    called = table[table["n_tools"] > 0]
    top = called["tool"].value_counts().index[:8]
    rate = pd.concat([pd.Series({"no tool called": (table.loc[table["n_tools"] == 0, "pause_ms"] > 5000).mean()}),
                      (called["pause_ms"] > 5000).groupby(called["tool"]).mean()[top]]).sort_values()
    bars = b.barh(rate.index, rate, height=0.62, color=BLUE)
    b.bar_label(bars, [f"{v:.0%}" for v in rate], padding=4, color=INK)
    b.set(title="Share of long pauses, by last tool", xlim=(0, 1.1), xticks=[])
    b.grid(False)
    b.tick_params(axis="y", colors=INK)
    fig.tight_layout(w_pad=3)
    save(fig, "pauses")


def learning(save):
    curves, names = load("learning_curves.json"), {"gru_plus": "GRU", "lstm_plus": "LSTM", "tcn_plus": "TCN", "transformer_plus": "Transformer"}
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), sharey=True)
    for ax, (key, name) in zip(axes, names.items()):
        for part, label, color in (("train", "users it trains on", BLUE), ("validation", "new users", ORANGE)):
            loss = np.array([r[part] for r in curves[key].values()])[:, 1:]  # without the value before training
            epochs = np.arange(1, loss.shape[1] + 1)
            ax.plot(epochs, loss.mean(0), color=color, marker="o", ms=5, mec="white", mew=1, label=label)
        ax.set(title=name, xlabel="epoch", xticks=[1, 2, 4, 6, 8])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("loss (binary cross-entropy)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "learning_curves")


def memory(save):
    s = load("example_session.json")
    p, y, state = np.array(s["p"]), np.array(s["long"]), np.array(s["state"])
    x = np.arange(1, len(p) + 1)
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 5.6), height_ratios=(1, 1.5), sharex=True)
    a.plot(x, p, color=GRAY, lw=1.2, zorder=1)
    for value, label, color in ((0, "was short", BLUE), (1, "was long", ORANGE)):
        a.scatter(x[y == value], p[y == value], s=42, color=color, edgecolor="white", linewidth=1, label=label, zorder=2)
    a.set(ylabel="predicted chance\nof a long pause", ylim=(-0.05, 1.05), title=f"What the GRU predicts at the first {len(p)} pauses of one session")
    a.legend(ncols=2, loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0.2)
    order = np.argsort([np.corrcoef(state[:, i], y)[0, 1] if state[:, i].std() > 0 else 0 for i in range(state.shape[1])])
    colors = LinearSegmentedColormap.from_list("memory", ["#1757ac", "#84b9f3", "#efefef", "#f49a9a", "#c22f30"])
    picture = b.imshow(state[:, order].T, aspect="auto", cmap=colors, vmin=-1, vmax=1, extent=(0.5, len(p) + 0.5, 64.5, 0.5), interpolation="nearest")
    b.set(title="The 64 memory cells at the same moments", xlabel="pause number in the session", ylabel="memory cell (sorted)", yticks=[1, 32, 64])
    b.grid(False)
    fig.tight_layout()
    fig.colorbar(picture, ax=[a, b], shrink=0.5, anchor=(0, 0.05), pad=0.015, label="value of the cell").outline.set_visible(False)
    save(fig, "gru_memory")


def models(save, scores, who):
    names = sorted(scores, key=lambda n: scores[n]["all"]["user_pr_auc"])
    values = [scores[n]["all"]["user_pr_auc"] for n in names]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.barh([LONG_NAMES[n] for n in names], values, height=0.62, color=[color_of(n) for n in names])
    ax.bar_label(bars, [f"{v:.3f}" for v in values], padding=4, color=INK)
    for label, color in (("neural network", BLUE), ("boosted trees", ORANGE), ("network + trees", AQUA), ("simple rule", GRAY)):
        ax.barh([0], [0], color=color, label=label)
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, -0.13), ncols=4)
    ax.set(title=f"PR-AUC, average per user ({who}, 29 users)", xlim=(0, 0.95), xticks=[])
    ax.grid(False)
    ax.tick_params(axis="y", colors=INK)
    save(fig, "all_models")


def differences(save, compared, who):
    rows = [("6 gru minus 5 trees", "GRU minus trees (main comparison)"), ("6+ gru minus 5+ trees", "GRU minus trees, richer inputs"),
            ("6 gru minus 6 gru memory wiped", "GRU: with memory minus wiped"), ("6 gru minus 4 gru no record", "GRU: with minus without user record"),
            ("mean 5+ and 6+ minus 5+ trees", "GRU + trees minus trees alone"), ("3 trees no record minus 7 local trees", "Trees: other users' data minus own data")]
    fig, ax = plt.subplots(figsize=(8.5, 3.7))
    for i, (key, _) in enumerate(reversed(rows)):
        c = compared[key]["all"]
        ax.plot([c["low"], c["high"]], [i, i], color="#84b9f3", lw=5, solid_capstyle="butt")
        ax.scatter(c["difference"], i, s=38, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(c["high"] + 0.004, i, f"{c['difference']:+.3f}".replace("-", "\u2212"), va="center")
    ax.axvline(0, color=SOFT, lw=1.5, ls=(0, (4, 2.7)))
    ax.set_yticks(range(len(rows)), [label for _, label in reversed(rows)], color=INK)
    ax.set(title=f"Difference in PR-AUC with 95% interval ({who})", xlabel="right of the dashed line: the first one is better")
    ax.margins(x=0.09, y=0.1)
    ax.grid(axis="y", visible=False)
    save(fig, "differences")


def confusion(save, scores, who):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4))
    blues = LinearSegmentedColormap.from_list("share", ["#f1f7fe", "#84b9f3", "#1757ac"])
    for ax, name in zip(axes, ("6 gru", "5 trees")):
        d = scores[name]["all"]["at_cutoff"]
        counts = np.array(d["seed_0_tn_fp_fn_tp"]).reshape(2, 2)
        share = counts / counts.sum(1, keepdims=True)
        ax.imshow(share, cmap=blues, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{counts[i, j]:,}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=12, color="white" if share[i, j] > 0.6 else INK)
        ax.set_xticks([0, 1], ["short", "long"], color=INK)
        ax.set_yticks([0, 1], ["short", "long"], color=INK)
        ax.set(title=LONG_NAMES[name][3:], xlabel="predicted", ylabel="actual")
        ax.axhline(0.5, color="white", lw=2), ax.axvline(0.5, color="white", lw=2)
        ax.grid(False)
        ax.spines[:].set_visible(False)
    fig.suptitle(f"Confusion matrices ({who}, seed 0, cutoff fixed on validation users). Percent of each row.", x=0.02, ha="left", fontsize=10, color=SOFT)
    fig.tight_layout()
    save(fig, "confusion")


def precision_recall(save, table, who):
    from sklearn.metrics import precision_recall_curve
    fig, ax = plt.subplots(figsize=(7, 4.8))
    y = table["y"].to_numpy()
    for name, label, color in (("6 gru", "GRU + user record", BLUE), ("5 trees", "Trees + user record", ORANGE),
                               ("7 local trees", "Trees, this user's data only", AQUA), ("2 tool table", "Tool table from other users", YELLOW)):
        precision, recall, _ = precision_recall_curve(y, table[f"{name}|0"].to_numpy())
        seen = recall > 0.01  # with fewer alarms than this, one pause more or less moves the line up and down
        ax.plot(recall[seen], precision[seen], color=color, label=label)
    ax.axhline(y.mean(), color=SOFT, lw=1.5, ls=(0, (4, 2.7)))
    ax.text(0.01, y.mean() + 0.015, f"guessing: {y.mean():.2f}", color=SOFT)
    ax.set(xlabel="recall: share of the long pauses that are found", ylabel="precision: share of the alarms that are right", xlim=(0, 1), ylim=(0, 1.02),
           title=f"Precision and recall, all pauses together ({who}, seed 0)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.27))
    save(fig, "precision_recall")


def cold_start(save, scores, who):
    parts = {"first_50": "first 50", "50_to_200": "50–200", "200_to_1000": "200–1,000", "over_1000": "over 1,000"}
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    x = np.arange(len(parts))
    for name, label, color, shift in (("6 gru", "GRU, pre-trained on other users", BLUE, -0.05), ("5 trees", "Trees, pre-trained on other users", ORANGE, 0.05),
                                      ("7 local trees", "Trees, this user's data only", AQUA, 0)):  # shifted a little, so no line hides another
        values = [scores[name][p]["pooled_pr_auc"] for p in parts]
        ax.plot(x + shift, values, color=color, marker="o", ms=8, mec="white", mew=1.5, label=label)
    base = [scores["6 gru"][p]["long_rate"] for p in parts]
    ax.set_xticks(x, list(parts.values()))
    ax.plot(x, base, color=SOFT, lw=1.5, ls=(0, (4, 2.7)), label="Guessing (share of long pauses)")
    ax.set(ylim=(0, 1), xlabel="how many pauses this user has had so far", ylabel="PR-AUC, all users together", title=f"From a new user's first pause onwards ({who})")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
    save(fig, "cold_start")


def unseen_tools(save):
    """Left: what each step gives when the tool names are hidden. Right: when the personal layer helps."""
    scores = load("adapt/rehearsal.json")["scores"]
    steps = {"unchanged": "Unchanged", "normal fixed": "+ counts by\nreal tool name", "hiding fixed": "+ hidden names\nin training",
             "hiding personal": "+ personal\nlast layer"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.24})
    x = np.arange(len(steps))
    for family, color, label, above in (("gru", BLUE, "GRU", False), ("trees", ORANGE, "Trees", True)):
        hidden = [scores[f"hidden/{family} {s}"]["all"] for s in steps]
        left.plot(x, hidden, color=color, marker="o", ms=8, mec="white", mew=1.5, label=f"{label}, all names hidden")
        for i, v in enumerate(hidden):
            left.annotate(f"{v:.3f}", (i, v), ((-10 if above else 10) if i < 2 else 0, 9 if above else -17), textcoords="offset points", ha="center", fontsize=9)
    known = scores["known/gru unchanged"]["all"]
    left.axhline(known, color=SOFT, lw=1.5, ls=(0, (4, 2.7)), label=f"GRU, unchanged, names known ({known:.3f})")
    left.set_xticks(x, list(steps.values()))
    left.set(ylim=(0.66, 0.86), xlim=(-0.4, 3.4), ylabel="PR-AUC, mean per user", title="Tools that were never seen")
    parts = {"first_50": "first 50", "50_to_200": "50–200", "200_to_1000": "200–1,000", "over_1000": "over 1,000"}
    at = np.arange(len(parts))
    for family, color, label, shift in (("gru", BLUE, "GRU", -0.22), ("trees", ORANGE, "Trees", 0.22)):
        gain = [scores[f"hidden/{family} hiding personal"]["by_position_pooled"][p] - scores[f"hidden/{family} hiding fixed"]["by_position_pooled"][p] for p in parts]
        right.bar(at + shift, gain, 0.42, color=color, label=label)
        for i, v in enumerate(gain):
            right.annotate(f"{v:+.3f}".replace("-", "−"), (i + shift, v), (0, 4 if v >= 0 else -12), textcoords="offset points", ha="center", fontsize=7.5)
    right.axhline(0, color=INK, lw=1)
    right.set_xticks(at, list(parts.values()))
    right.set(ylim=(-0.032, 0.036), xlabel="how many pauses this user has had so far", ylabel="change in PR-AUC, all users together", title="What the personal layer adds")
    right.grid(axis="x", visible=False), left.grid(axis="x", visible=False)
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, fontsize=9), right.legend(loc="lower right")
    save(fig, "unseen_tools")


def codex_test(save):
    """Left: what each step gives on Codex. Right: what the full method gives each Codex user."""
    scores = load("codex/scores.json")["scores"]
    steps = {"unchanged": "Unchanged", "normal fixed": "+ counts by\nreal tool name", "hiding fixed": "+ hidden names\nin training",
             "hiding personal": "+ personal\nlast layer"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.24})
    x = np.arange(len(steps))
    for family, color, label, above in (("gru", BLUE, "GRU", True), ("trees", ORANGE, "Trees", False)):
        values = [scores[f"{family} {s}"]["all"] for s in steps]
        left.plot(x, values, color=color, marker="o", ms=8, mec="white", mew=1.5, label=label)
        for i, v in enumerate(values):
            left.annotate(f"{v:.3f}", (i, v), ((-10 if above else 10) if i < 2 else 0, 9 if above else -17), textcoords="offset points", ha="center", fontsize=9)
    own = scores["7 local trees"]["all"]
    left.axhline(own, color=SOFT, lw=1.5, ls=(0, (4, 2.7)), label=f"Trees, this user's data only ({own:.3f})")
    left.set_xticks(x, list(steps.values()))
    left.set(ylim=(0.6, 0.92), xlim=(-0.4, 3.4), ylabel="PR-AUC, mean per user", title="Trained on Claude Code, tested on Codex")
    full, rival = scores["gru hiding personal"]["users"], scores["gru normal fixed"]["users"]
    gain = sorted((full[u] - rival[u] for u in full), reverse=True)
    right.bar(np.arange(len(gain)), gain, 0.8, color=BLUE)
    right.axhline(0, color=INK, lw=1)
    right.set_xticks([])
    right.set(xlabel=f"the {len(gain)} Codex users, sorted", ylabel="change in PR-AUC", title="Full method minus main rival (GRU)")
    right.grid(axis="x", visible=False), left.grid(axis="x", visible=False)
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3, fontsize=9)
    save(fig, "codex")


def main():
    if sys.argv[1:] not in (["test"], ["validation"], ["adapt"], ["codex"]):
        sys.exit(__doc__)
    mode = sys.argv[1]
    folder, who = (ROOT / "figures" / "validation", "validation users") if mode == "validation" else (ROOT / "figures", "test users")
    folder.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(folder / f"{name}.png")
        plt.close(fig)
        print(folder / f"{name}.png")

    if mode == "adapt":
        return unseen_tools(save)
    if mode == "codex":
        return codex_test(save)
    result = load(("final" if mode == "test" else "rehearsal") + "/scores.json")
    table = pd.read_pickle(ROOT / "data" / "final" / f"{mode}_5s.pkl")
    network(save), pauses(save), learning(save), memory(save)
    models(save, result["scores"], who), differences(save, result["comparisons"]["5s"], who), confusion(save, result["scores"], who)
    precision_recall(save, table[table["counted"] == 1], who), cold_start(save, result["scores"], who)


if __name__ == "__main__":
    main()
