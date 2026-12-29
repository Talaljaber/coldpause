"""Step 2: turn the TraceLab trace into one table with one row per pause.

Run from the project folder:  .venv/Scripts/python.exe src/build_dataset.py
Reads   data/syfi_coding_trace.jsonl.gz
Writes  data/pauses.csv, results/dataset_counts.json, results/folds.json

All times are whole milliseconds (integers), so comparing two times is exact.
"""
import collections
import gzip
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRACE = ROOT / "data" / "syfi_coding_trace.jsonl.gz"
TRACE_SHA256 = "9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b"
LONG_MS = 5000
FOLDS = 5
EXTRA = ["result_chars", "message_chars", "had_error", "text_chars", "model"]
KEY = ["user", "start_ms"]  # two pauses with the same key are copies of one event
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def to_ms(text):
    """'2026-01-31T10:20:30.123Z' -> milliseconds since 1970, as an integer."""
    moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return (moment - EPOCH) // timedelta(milliseconds=1)


def latest(events, kinds):
    """Time of the last event of one of these kinds, or None if there is none."""
    times = [to_ms(e["timestamp"]) for e in events if e.get("event_type") in kinds and e.get("timestamp")]
    return max(times, default=None)


def read_sessions(path):
    """session_id -> list of rounds, sorted by round_index. Claude sessions only."""
    sessions = collections.defaultdict(list)
    with gzip.open(path, "rb") as file:
        for line in file:
            row = json.loads(line)
            if row.get("provider") != "claude":
                continue
            events = row.get("timing_events") or []
            tools = row.get("tools") or []
            sessions[row["session_id"]].append({
                "round": row["round_index"],
                "user": row["user"],
                "in_ms": latest(events, ("user_message", "tool_result")),
                "out_ms": latest(events, ("reasoning", "text", "tool_call")),
                "input_tokens": row["input_tokens_total"] or 0,
                "output_tokens": row["output_tokens"] or 0,
                "new_tokens": row["newly_append_tokens"] or 0,
                "tool": (tools[-1].get("tool_name") or "UNKNOWN") if tools else "NONE",
                "n_tools": len(tools),
                "tool_chars": sum(t.get("input_chars") or 0 for t in tools),
                "from_user": int((row["current_user_message_count"] or 0) > 0),
                "result_chars": row.get("current_tool_result_chars") or 0,  # the results this round had to read
                "message_chars": row.get("current_user_message_chars") or 0,
                "had_error": int(any(e.get("is_error") for e in events if e.get("event_type") == "tool_result")),
                "text_chars": sum(e.get("content_chars") or 0 for e in events if e.get("event_type") == "text"),
                "model": row.get("model") or "",
            })
    for rounds in sessions.values():
        rounds.sort(key=lambda r: r["round"])
    return dict(sessions)


def has_repeated_round(rounds):
    return len({r["round"] for r in rounds}) < len(rounds)


def make_pauses(session_id, rounds):
    """One row per pause. A pause runs from the end of one round's output to the next round's input."""
    rows = []
    previous = [0, 0, 0]  # the last three pauses of this session in ms, newest first
    for now, following in zip(rounds, rounds[1:]):
        if following["round"] != now["round"] + 1:
            continue
        if now["out_ms"] is None or following["in_ms"] is None:
            continue
        gap = following["in_ms"] - now["out_ms"]
        pause = max(0, gap)
        rows.append({
            "user": now["user"], "session": session_id, "round": now["round"],
            "start_ms": now["out_ms"], "end_ms": now["out_ms"] + pause, "pause_ms": pause,
            "was_negative": int(gap < 0),
            "tool": now["tool"], "n_tools": now["n_tools"], "tool_chars": now["tool_chars"],
            "input_tokens": now["input_tokens"], "output_tokens": now["output_tokens"],
            "new_tokens": now["new_tokens"], "from_user": now["from_user"],
            "last1_ms": previous[0], "last2_ms": previous[1], "last3_ms": previous[2],
        })
        rows[-1].update({name: now.get(name, 0) for name in EXTRA})
        rows[-1]["think_ms"] = max(0, now["out_ms"] - now["in_ms"]) if now["in_ms"] is not None else 0
        previous = [pause, previous[0], previous[1]]
    return rows


def mark_counted(table):
    """counted = 1 for the copy of each event that ends first, 0 for its other copies."""
    order = table.sort_values(KEY + ["end_ms", "session", "round"], kind="stable")
    table["counted"] = (~order.duplicated(KEY, keep="first")).astype(int)  # pandas matches rows by their index
    return table


def add_user_position(table):
    """How many counted pauses of this user started before this one: 0 for the first."""
    table = table.sort_values(["user", "start_ms", "session", "round"], kind="stable").reset_index(drop=True)
    table["user_pos"] = table.groupby("user")["counted"].cumsum() - table["counted"]
    return table


def users_sharing_events(table):
    """Groups of users that have the same event. Expected: none."""
    owners = table.groupby(["start_ms", "input_tokens", "output_tokens"])["user"].unique()
    return sorted({tuple(sorted(users)) for users in owners if len(users) > 1})


def make_folds(table):
    """Deal users into folds, largest first, in the order 0 1 2 3 4 4 3 2 1 0 0 1 ..."""
    sizes = table.groupby("user")["counted"].sum()
    ranked = sorted(sizes.index, key=lambda user: (-sizes[user], user))
    snake = list(range(FOLDS)) + list(range(FOLDS - 1, -1, -1))
    return {user: snake[i % len(snake)] for i, user in enumerate(ranked)}


def summary(table):
    counted = table[table["counted"] == 1]
    per_user = counted.groupby("user").size()
    no_tool = counted["n_tools"] == 0
    is_long = counted["pause_ms"] > LONG_MS
    return {
        "sessions_with_a_pause": int(table["session"].nunique()),
        "pauses": len(counted),
        "users": int(counted["user"].nunique()),
        "users_with_200_or_more": int((per_user >= 200).sum()),
        "smallest_user": int(per_user.min()),
        "largest_user_share": round(float(per_user.max() / len(counted)), 4),
        "negative_set_to_zero": int(counted["was_negative"].sum()),
        "long_rate_5s": round(float(is_long.mean()), 4),
        "long_rate_10s": round(float((counted["pause_ms"] > 10000).mean()), 4),
        "long_rate_30s": round(float((counted["pause_ms"] > 30000).mean()), 4),
        "median_s": round(float(counted["pause_ms"].median()) / 1000, 3),
        "p75_s": round(float(counted["pause_ms"].quantile(0.75)) / 1000, 3),
        "p90_s": round(float(counted["pause_ms"].quantile(0.90)) / 1000, 3),
        "after_no_tool": {"pauses": int(no_tool.sum()), "long_rate_5s": round(float(is_long[no_tool].mean()), 4)},
        "after_tool": {"pauses": int((~no_tool).sum()), "long_rate_5s": round(float(is_long[~no_tool].mean()), 4)},
    }


def copy_report(table):
    """What the "count each event once" rule removed."""
    copies = table[table["counted"] == 0]
    groups = table[table.duplicated(KEY, keep=False)].groupby(KEY)["pause_ms"]
    lost = copies.groupby("user").size() / table.groupby("user").size()
    by_session = table.groupby("session")["counted"]
    return {
        "rows_not_counted": len(copies),
        "events_with_copies": int(groups.ngroups),
        "events_whose_copies_differ_in_length": int((groups.nunique() > 1).sum()),
        "events_whose_copies_differ_in_label": int((groups.agg(lambda p: (p > LONG_MS).nunique()) > 1).sum()),
        "sessions_with_a_copy": int((by_session.min() == 0).sum()),
        "sessions_with_only_copies": int((by_session.max() == 0).sum()),
        "largest_share_lost_by_one_user": round(float(lost.max()), 4) if len(copies) else 0.0,
    }


def main():
    found = hashlib.sha256(TRACE.read_bytes()).hexdigest()
    if found != TRACE_SHA256:
        raise SystemExit(f"{TRACE} is not the expected file (SHA-256 {found})")

    sessions = read_sessions(TRACE)
    repeated = {s for s, rounds in sessions.items() if has_repeated_round(rounds)}
    rows = [row for s, rounds in sessions.items() for row in make_pauses(s, rounds)]
    everything = pd.DataFrame(rows)

    before = summary(everything.assign(counted=1))
    dropped = everything[everything["session"].isin(repeated)]
    table = everything[~everything["session"].isin(repeated)].reset_index(drop=True)
    table = add_user_position(mark_counted(table))

    shared = users_sharing_events(table)
    if shared:
        raise SystemExit(f"These users share events and must share a fold: {shared}")
    folds = make_folds(table)

    counts = {
        "trace_sha256": found,
        "sessions_in_trace": len(sessions),
        "sessions_kept": len(sessions) - len(repeated),
        "before_cleaning": before,
        "dropped_repeated_round_index": {
            "sessions": len(repeated), "pauses": len(dropped),
            "users": {u: {"pauses_before": int((everything["user"] == u).sum()), "dropped": int(n)}
                      for u, n in dropped.groupby("user").size().items()},
        },
        "copies": copy_report(table),
        "users_sharing_events": len(shared),
        "after_cleaning": summary(table),
        "folds": [{"fold": k,
                   "users": sum(f == k for f in folds.values()),
                   "pauses": int(table[(table["user"].map(folds) == k)]["counted"].sum())} for k in range(FOLDS)],
    }
    table.to_csv(ROOT / "data" / "pauses.csv", index=False, lineterminator="\n")
    (ROOT / "results" / "folds.json").write_text(json.dumps(folds, indent=1, sort_keys=True) + "\n")
    (ROOT / "results" / "dataset_counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
