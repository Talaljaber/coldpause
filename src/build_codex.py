"""Turns the Codex sessions of the trace into a pause table like data/pauses.csv.

Run from the project folder:  .venv/Scripts/python.exe src/build_codex.py          the table and its counts
                              .venv/Scripts/python.exe src/build_codex.py claude   test: same rule on Claude sessions
Writes  data/codex_pauses.csv, results/adapt/codex_counts.json, results/adapt/codex_rule_on_claude.json
No model is used here and no model is scored.

A Claude round holds the results of the round before it. A Codex round often holds the results of its own
calls. So the end of a pause is found by time: the latest input before the next round's first output.
Old Codex versions wrote a call and its result at the same moment. The length of those tools was never
recorded, so sessions in which most calls look like that are left out.
"""
import collections
import gzip
import json
import sys

import numpy as np
import pandas as pd

from build_dataset import (ROOT, TRACE, add_user_position, has_repeated_round, make_pauses, mark_counted, summary,
                           to_ms, users_sharing_events)

OUTPUT = ("reasoning", "text", "tool_call")
SAME_MOMENT_MS = 10


def output_times(events):
    return sorted(to_ms(e["timestamp"]) for e in events if e.get("event_type") in OUTPUT and e.get("timestamp"))


def input_times(events, own_calls):
    """User messages, and results of calls that an earlier round made."""
    return [to_ms(e["timestamp"]) for e in events if e.get("timestamp") and (e.get("event_type") == "user_message" or (
        e.get("event_type") == "tool_result" and e.get("tool_call_id") not in own_calls))]


def read_sessions(provider):
    """session_id -> list of rounds, sorted by round_index."""
    sessions = collections.defaultdict(list)
    with gzip.open(TRACE, "rb") as file:
        for line in file:
            if provider.encode() not in line:  # quick test, so that most lines need no parsing
                continue
            row = json.loads(line)
            if row.get("provider") != provider:
                continue
            events, tools = row.get("timing_events") or [], row.get("tools") or []
            sessions[row["session_id"]].append({
                "round": row["round_index"], "user": row["user"],
                "outputs": output_times(events), "inputs": input_times(events, {t.get("tool_call_id") for t in tools}),
                "results": [to_ms(t["result_at"]) for t in tools if t.get("result_at")],
                "call_ms": [to_ms(t["result_at"]) - to_ms(t["emitted_at"]) for t in tools if t.get("result_at") and t.get("emitted_at")],
                "timer_ms": tools[0].get("tool_internal_latency_ms") if len(tools) == 1 else None,
                "input_tokens": row["input_tokens_total"] or 0, "output_tokens": row["output_tokens"] or 0,
                "new_tokens": row["newly_append_tokens"] or 0,
                "tool": (tools[-1].get("tool_name") or "UNKNOWN") if tools else "NONE", "n_tools": len(tools),
                "tool_chars": sum(t.get("input_chars") or 0 for t in tools),
                "from_user": int((row["current_user_message_count"] or 0) > 0),
            })
    for rounds in sessions.values():
        rounds.sort(key=lambda r: r["round"])
        for now, following in zip(rounds, rounds[1:] + [None]):
            now["out_ms"] = now["outputs"][-1] if now["outputs"] else None
            now.setdefault("in_ms", None)
            if following is not None:  # make_pauses reads the end of a pause from the next round
                first_output = following["outputs"][0] if following["outputs"] else float("inf")
                arrived = [t for t in now["results"] + following["inputs"] if t <= first_output]
                following["in_ms"] = max(arrived, default=None)
    return dict(sessions)


def without_tool_times(rounds):
    """True if more than half of the session's calls and results were written at the same moment."""
    spans = [ms for r in rounds for ms in r["call_ms"]]
    return bool(spans) and np.mean(np.array(spans) <= SAME_MOMENT_MS) > 0.5


def pause_table(sessions):
    rows = [row for s, rounds in sessions.items() if not has_repeated_round(rounds) for row in make_pauses(s, rounds)]
    return add_user_position(mark_counted(pd.DataFrame(rows)))


def pairs_without_a_time(sessions):
    """Neighbouring rounds that give no pause, and why."""
    why = collections.Counter()
    for rounds in sessions.values():
        for now, following in zip(rounds, rounds[1:]):
            why["pairs"] += 1
            why["round index jumps"] += following["round"] != now["round"] + 1
            why["no output time"] += now["out_ms"] is None
            why["no input before the next output"] += following["in_ms"] is None
    return dict(why)


def against_timers(table, sessions):
    """Some tools report their own running time. For rounds with one call, compare that with our pause."""
    timers = {(s, r["round"]): r["timer_ms"] for s, rounds in sessions.items() for r in rounds if r["timer_ms"] is not None}
    rows = table[(table["counted"] == 1) & (table["n_tools"] == 1)]
    timer = pd.Series([timers.get(key) for key in zip(rows["session"], rows["round"])], index=rows.index, dtype=float).dropna()
    rows = rows.loc[timer.index]
    same, gap = (rows["pause_ms"] > 5000) == (timer > 5000), rows["pause_ms"] - timer
    by_tool = same.groupby(rows["tool"]).agg(["size", "mean"]).sort_values("size", ascending=False).head(6)
    return {"pauses_compared": len(rows), "same_label_5s": round(float(same.mean()), 4),
            "gap_ms_at_5_50_95_percent": [float(q) for q in gap.quantile([0.05, 0.5, 0.95])],
            "by_tool_size_and_same_label": {t: [int(n), round(float(m), 4)] for t, (n, m) in by_tool.iterrows()}}


def same_rule_on_claude():
    """The new rule on the Claude sessions, compared with data/pauses.csv."""
    new = pause_table(read_sessions("claude"))
    old = pd.read_csv(ROOT / "data" / "pauses.csv", keep_default_na=False)
    both = old.merge(new[["session", "round", "pause_ms"]], on=["session", "round"], suffixes=("", "_new"))
    return {"old_rows": len(old), "new_rows": len(new), "in_both": len(both),
            "same_length": round(float((both["pause_ms"] == both["pause_ms_new"]).mean()), 6),
            "different_labels_5s": int(((both["pause_ms"] > 5000) != (both["pause_ms_new"] > 5000)).sum())}


def build():
    everything = read_sessions("codex")
    dropped = {s for s, rounds in everything.items() if without_tool_times(rounds)}
    sessions = {s: rounds for s, rounds in everything.items() if s not in dropped}
    table = pause_table(sessions)
    assert not users_sharing_events(table)
    claude_users = set(json.loads((ROOT / "results" / "folds.json").read_text()))
    sizes = table[table["counted"] == 1].groupby("user").size().sort_values(ascending=False)
    big = sizes[sizes >= 200].index
    is_long = table[table["counted"] == 1].groupby("user")["pause_ms"].apply(lambda p: (p > 5000).mean())
    table.to_csv(ROOT / "data" / "codex_pauses.csv", index=False, lineterminator="\n")
    return {
        "sessions": len(everything), "sessions_without_tool_times_dropped": len(dropped),
        "calls_in_dropped_sessions": sum(r["n_tools"] for s in dropped for r in everything[s]),
        "sessions_with_repeated_rounds_dropped": sum(has_repeated_round(r) for r in sessions.values()),
        "pairs": pairs_without_a_time(sessions), "copies_not_counted": int((table["counted"] == 0).sum()),
        "after_cleaning": summary(table),
        "big_users": {"all": len(big), "not_in_claude_data": int((~big.isin(claude_users)).sum()),
                      "with_only_long_or_only_short_pauses": int(is_long[big].isin([0, 1]).sum())},
        "share_of_two_largest_users": round(float(sizes.iloc[:2].sum() / sizes.sum()), 4),
        "tools": table.loc[table["counted"] == 1, "tool"].value_counts().head(12).to_dict(),
        "check_tool_timers": against_timers(table, sessions),
    }


def main():
    claude = sys.argv[1:] == ["claude"]
    counts = same_rule_on_claude() if claude else build()
    (ROOT / "results" / "adapt").mkdir(exist_ok=True)
    name = "codex_rule_on_claude.json" if claude else "codex_counts.json"
    (ROOT / "results" / "adapt" / name).write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
