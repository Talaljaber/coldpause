"""Checks data/pauses.csv and results/folds.json. Stops with an error at the first problem.

Run from the project folder:  .venv/Scripts/python.exe src/check_dataset.py
The expected raw numbers come from the project plan, which was written before this code.
"""
import gzip
import json
import tempfile
from pathlib import Path

import pandas as pd

from build_dataset import KEY, LONG_MS, make_folds, make_pauses, mark_counted, read_sessions

ROOT = Path(__file__).resolve().parent.parent


def check(name, ok):
    print("ok  " if ok else "FAIL", name)
    if not ok:
        raise SystemExit(1)


def check_small_example():
    """A made-up session whose answers are easy to work out by hand."""
    def one_round(index, in_ms, out_ms, tool="Bash"):
        return {"round": index, "user": "u", "in_ms": in_ms, "out_ms": out_ms, "input_tokens": 10 + index,
                "output_tokens": 1, "new_tokens": 1, "tool": tool, "n_tools": 1, "tool_chars": 1, "from_user": 0}

    rounds = [one_round(0, 0, 1000), one_round(1, 7000, 8000), one_round(2, 7900, 9000),
              one_round(3, 9100, None), one_round(4, 9500, 9600), one_round(6, 9900, 9950)]
    rows = make_pauses("s", rounds)
    # 0->1 is 6000 ms. 1->2 is -100, so 0. 2->3 is 100. 3->4 has no start. 4->6 skips a round.
    check("example: pause lengths", [r["pause_ms"] for r in rows] == [6000, 0, 100])
    check("example: history holds only earlier pauses",
          [(r["last1_ms"], r["last2_ms"], r["last3_ms"]) for r in rows] == [(0, 0, 0), (6000, 0, 0), (0, 6000, 0)])

    # The same event in two sessions: the copy that ends first is counted, whatever the row order.
    copy = dict(rows[0], session="a", end_ms=99000, pause_ms=98000)
    for order in ([rows[0], copy], [copy, rows[0]]):
        marked = mark_counted(pd.DataFrame(order))
        check("example: the copy that ends first is counted", marked[marked["counted"] == 1]["session"].tolist() == ["s"])


def check_small_trace():
    """A made-up trace file. Every round has its own values, so a value from the wrong round is noticed."""
    def line(index, tools, tokens, message_count, events, provider="claude"):
        return {"provider": provider, "session_id": "s", "user": "u", "round_index": index,
                "input_tokens_total": tokens, "output_tokens": tokens + 1, "newly_append_tokens": tokens + 2,
                "current_user_message_count": message_count,
                "tools": [{"tool_name": name, "input_chars": size, "result_chars": 999} for name, size in tools],
                "current_tool_result_chars": tokens + 3, "current_user_message_chars": tokens + 4, "model": f"m{index}",
                "timing_events": [{"event_type": kind, "timestamp": f"2026-01-01T00:00:{second}Z",
                                   "is_error": index == 1, "content_chars": tokens + 5} for kind, second in events]}

    lines = [  # out of order on purpose
        line(1, [], 200, 0, [("tool_result", "09.250"), ("tool_result", "09.750"), ("text", "11.000")]),
        line(0, [("Read", 5), ("Bash", 7)], 100, 1, [("user_message", "00.000"), ("tool_call", "02.500"), ("text", "01.000")]),
        line(2, [("Grep", 9)], 300, 1, [("user_message", "31.000"), ("reasoning", "32.000")]),
        line(3, [("Other", 1)], 400, 1, [("user_message", "40.000")], provider="codex"),
    ]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trace.jsonl.gz"
        path.write_bytes(gzip.compress("\n".join(json.dumps(x) for x in lines).encode()))
        rows = make_pauses("s", read_sessions(path)["s"])
    names = ("pause_ms", "tool", "n_tools", "tool_chars", "input_tokens", "output_tokens", "new_tokens", "from_user")
    check("made-up trace: every input comes from the round before the pause", [tuple(r[n] for n in names) for r in rows] ==
          [(7250, "Bash", 2, 12, 100, 101, 102, 1), (20000, "NONE", 0, 0, 200, 201, 202, 0)])

    names = ("result_chars", "message_chars", "had_error", "text_chars", "model", "think_ms")
    check("made-up trace: so does every extra input", [tuple(r[n] for n in names) for r in rows] ==
          [(103, 104, 0, 105, "m0", 2500), (203, 204, 1, 205, "m1", 1250)])

    sizes = {f"u{i:02}": 100 - i for i in range(12)}
    dealt = make_folds(pd.DataFrame({"user": list(sizes), "counted": list(sizes.values())}))
    check("folds are dealt 0 1 2 3 4 4 3 2 1 0 0 1", [dealt[u] for u in sizes] == [0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 1])


def main():
    check_small_example()
    check_small_trace()
    table = pd.read_csv(ROOT / "data" / "pauses.csv", keep_default_na=False)
    folds = json.loads((ROOT / "results" / "folds.json").read_text())
    counts = json.loads((ROOT / "results" / "dataset_counts.json").read_text())
    counted = table[table["counted"] == 1]

    before = counts["before_cleaning"]
    check("raw numbers match the project plan",
          (counts["sessions_in_trace"], before["pauses"], before["users"], before["negative_set_to_zero"]) == (2676, 137115, 36, 17))
    check("raw rows = dropped + copies + counted",
          before["pauses"] == counts["dropped_repeated_round_index"]["pauses"] + counts["copies"]["rows_not_counted"] + len(counted))

    check("each event is counted exactly once",
          not counted.duplicated(KEY).any() and len(counted) == len(table.drop_duplicates(KEY)))
    content = ["user", "start_ms", "tool", "n_tools", "tool_chars", "new_tokens"]
    check("no counted event has a copy under another output length", not counted.duplicated(content).any())
    first_end = table.groupby(KEY)["end_ms"].transform("min")
    check("the counted copy ends first", bool((counted["end_ms"] == first_end[counted.index]).all()))
    check("a session belongs to one user", bool((table.groupby("session")["user"].nunique() == 1).all()))
    check("no round appears twice in a session", not table.duplicated(["session", "round"]).any())
    check("end = start + pause, never negative",
          bool((table["end_ms"] - table["start_ms"] == table["pause_ms"]).all() and (table["pause_ms"] >= 0).all()))
    check("tool is NONE exactly when no tool was called", bool(((table["tool"] == "NONE") == (table["n_tools"] == 0)).all()))

    # The history inputs again, computed another way.
    by_round = table.sort_values(["session", "round"])
    groups = by_round.groupby("session")
    for k in (1, 2, 3):
        check(f"last{k}_ms is the pause {k} rows earlier in the session",
              bool((groups["pause_ms"].shift(k, fill_value=0) == by_round[f"last{k}_ms"]).all()))
    late = groups["end_ms"].shift(1) > by_round["start_ms"]
    print(f"     pauses that start before the session's previous pause ended: {int(late.sum())}")

    check("folds follow the rule", folds == make_folds(table))
    check("every user has one fold, 0 to 4", set(folds) == set(table["user"]) and set(folds.values()) == set(range(5)))
    check("the five largest users are in different folds",
          len({folds[u] for u in counted.groupby("user").size().nlargest(5).index}) == 5)
    positions = counted.groupby("user")["user_pos"]
    check("counted pauses are numbered 0, 1, 2, ... for each user",
          bool((positions.max() == positions.size() - 1).all() and (positions.nunique() == positions.size()).all()))
    check("long rate matches the saved file",
          round(float((counted["pause_ms"] > LONG_MS).mean()), 4) == counts["after_cleaning"]["long_rate_5s"])
    print("all checks passed")


if __name__ == "__main__":
    main()
