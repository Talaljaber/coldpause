"""Turns the pause table into numbers for the models.

Everything learned from people (tool list, rates) uses only `fit_users`.
Everything about the row's own user uses only pauses that ended before the row's pause started.
"""
import heapq
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TOP_TOOLS = 40       # tools get ids 0..39, every other tool gets id 40
RATE_WEIGHT = 10     # pulls a tool's rate towards the rate over all tools
RECORD_WEIGHT = 20   # pulls a user's own rate towards other users' rate

BASE_NAMES = ["n_tools", "log_input", "log_output", "log_new", "log_tool_chars", "log_round",
              "log_last1", "log_last2", "log_last3", "from_user"]
RECORD_NAMES = ["tool_rate_others", "tool_rate_user", "log_tool_count", "all_rate_user", "log_all_count"]


def load_table():
    """All pauses, sorted by user and then by start time."""
    return pd.read_csv(ROOT / "data" / "pauses.csv", keep_default_na=False)


def labels(table, threshold_s):
    return (table["pause_ms"].to_numpy() > threshold_s * 1000).astype(int)


def base_inputs(table):
    """What the round itself and this session's last three pauses tell us."""
    columns = [table["n_tools"]]
    columns += [np.log1p(table[c]) for c in ("input_tokens", "output_tokens", "new_tokens", "tool_chars", "round")]
    columns += [np.log1p(table[c] / 1000) for c in ("last1_ms", "last2_ms", "last3_ms")]
    columns += [table["from_user"]]
    return np.column_stack(columns).astype(np.float32)


def tool_ids(tools, fit_tools):
    """The most common tools in fit_tools get ids 0, 1, 2, ... A tie goes to the alphabet."""
    sizes = pd.Series(fit_tools).value_counts()
    ranked = sorted(sizes.index, key=lambda t: (-sizes[t], t))[:TOP_TOOLS]
    ids = {tool: i for i, tool in enumerate(ranked)}
    return np.array([ids.get(t, TOP_TOOLS) for t in tools])


def rates_from_others(users, tool, y, counted, fit_users):
    """For each row: long rate of its tool, and of all tools, among fit users other than the row's own user."""
    fit = counted & np.isin(users, list(fit_users))
    shape = TOP_TOOLS + 1
    all_count = np.bincount(tool[fit], minlength=shape).astype(float)
    all_long = np.bincount(tool[fit], weights=y[fit], minlength=shape)
    tool_rate, overall = np.zeros(len(y)), np.zeros(len(y))
    for user in np.unique(users):
        rows = users == user
        own = rows & fit  # empty for a validation or test user, so nothing is subtracted
        count = all_count - np.bincount(tool[own], minlength=shape)
        long = all_long - np.bincount(tool[own], weights=y[own], minlength=shape)
        g = long.sum() / count.sum()
        tool_rate[rows] = ((long + RATE_WEIGHT * g) / (count + RATE_WEIGHT))[tool[rows]]
        overall[rows] = g
    return tool_rate, overall


def finished_pauses(start, end, counted):
    """For one user's rows in start order: the counted rows in the order in which they ended,
    and for each row how many of those had ended when it started. A row never sees itself."""
    order, done, running = [], np.zeros(len(start), int), []
    for i in range(len(start)):
        while running and running[0][0] <= start[i]:
            order.append(heapq.heappop(running)[1])
        done[i] = len(order)
        if counted[i]:
            heapq.heappush(running, (end[i], i))
    return np.array(order, int), done


def user_record(table, tool, y):
    """For each row, from this user's finished pauses: count and long count for this tool, then for all tools."""
    result = np.zeros((len(table), 4))
    start, end = table["start_ms"].to_numpy(), table["end_ms"].to_numpy()
    counted, users = table["counted"].to_numpy() == 1, table["user"].to_numpy()
    for user in np.unique(users):
        rows = np.flatnonzero(users == user)
        order, done = finished_pauses(start[rows], end[rows], counted[rows])
        count, long, seen = np.zeros(TOP_TOOLS + 1), np.zeros(TOP_TOOLS + 1), 0
        for i, row in enumerate(rows):
            while seen < done[i]:
                past = rows[order[seen]]
                count[tool[past]] += 1
                long[tool[past]] += y[past]
                seen += 1
            result[row] = count[tool[row]], long[tool[row]], count.sum(), long.sum()
    return result


def user_weights(users, rows):
    """A user with n training pauses gets weight max(n, 200) ^ -0.5 per pause. The average weight is 1."""
    names, where, sizes = np.unique(users[rows], return_inverse=True, return_counts=True)
    w = np.zeros(len(users), np.float32)
    w[rows] = (np.maximum(sizes, 200) ** -0.5)[where]
    return w / w[rows].mean()


def command_record(table, y):
    """For each row, from this user's finished pauses with the same tool, and with the same tool and the same
    command length (most likely the same command). Also how many of this user's pauses are running now."""
    result = np.zeros((len(table), 7))
    start, end = table["start_ms"].to_numpy(), table["end_ms"].to_numpy()
    counted, users = table["counted"].to_numpy() == 1, table["user"].to_numpy()
    tools, chars = table["tool"].to_numpy(), table["tool_chars"].to_numpy()
    log = np.log1p(table["pause_ms"].to_numpy() / 1000)
    for user in np.unique(users):
        rows = np.flatnonzero(users == user)
        order, done = finished_pauses(start[rows], end[rows], counted[rows])
        started = np.cumsum(counted[rows]) - counted[rows]
        past, seen = {}, 0  # key -> [count, long count, sum of log lengths, last log length]
        for i, row in enumerate(rows):
            while seen < done[i]:
                j = rows[order[seen]]
                for key in (tools[j], (tools[j], chars[j])):
                    entry = past.setdefault(key, [0, 0, 0.0, 0.0])
                    entry[0], entry[1], entry[2], entry[3] = entry[0] + 1, entry[1] + y[j], entry[2] + log[j], log[j]
                seen += 1
            same_tool = past.get(tools[row], [0, 0, 0.0, -1.0])
            same_command = past.get((tools[row], chars[row]), [0, 0, 0.0, -1.0])
            result[row] = [same_command[0], same_command[1], same_command[3], same_tool[2] / max(same_tool[0], 1),
                           same_tool[3], started[i] - done[i], same_tool[0]]
    return result


class Inputs:
    """All inputs for one split. Rows are those of `table`, which must not hold any other user's rows."""

    def __init__(self, table, fit_users, threshold_s=5):
        self.table = table
        self.users = table["user"].to_numpy()
        self.counted = table["counted"].to_numpy() == 1
        self.y = labels(table, threshold_s)
        self.fit = np.isin(self.users, list(fit_users))
        fit_rows = self.fit & self.counted
        self.tool = tool_ids(table["tool"].to_numpy(), table["tool"].to_numpy()[fit_rows])
        self.base = base_inputs(table)
        self.tool_rate, self.overall = rates_from_others(self.users, self.tool, self.y, self.counted, fit_users)
        self.record = user_record(table, self.tool, self.y)

    def about_round(self):
        t = self.table
        return [np.log1p(t["result_chars"]), np.log1p(t["message_chars"]), t["had_error"], np.log1p(t["think_ms"] / 1000),
                np.log1p(t["text_chars"]), t["model"].str.contains("opus"), t["model"].str.contains("haiku")]

    def plus_no_record(self):
        """The richer inputs without anything about this user's earlier pauses outside the session."""
        return np.column_stack([self.base, self.tool_rate, *self.about_round()]).astype(np.float32)

    def plus(self, cap):
        """with_record, and the richer inputs."""
        t = self.table
        count, long, last, tool_mean, tool_last, running, _ = command_record(t, self.y).T
        old = self.with_record(cap)
        about_round = self.about_round()
        user_rate = old[:, self.base.shape[1] + 1]  # this user's rate for the tool
        extra = [*about_round, np.log1p(np.minimum(count, cap)), (long + 2 * user_rate) / (count + 2), last,
                 tool_mean, tool_last, np.log1p(running)]
        return np.column_stack([old] + extra).astype(np.float32)

    def session_summary(self):
        """From this session's earlier pauses: how many, their long rate, and their mean log length."""
        rows = pd.DataFrame({"session": self.table["session"], "round": self.table["round"], "long": self.y,
                             "log": np.log1p(self.table["pause_ms"] / 1000)}).sort_values(["session", "round"])
        groups = rows.groupby("session")
        n = groups.cumcount()
        before = [(groups[c].cumsum() - rows[c]) / n.clip(lower=1) for c in ("long", "log")]
        return pd.concat([np.log1p(n), *before], axis=1).sort_index().to_numpy(np.float32)

    def with_record(self, cap):
        """The base inputs plus the five inputs about this user so far. Counts above `cap` look like `cap`."""
        count, long, all_count, all_long = self.record.T
        extra = [self.tool_rate,
                 (long + RECORD_WEIGHT * self.tool_rate) / (count + RECORD_WEIGHT),
                 np.log1p(np.minimum(count, cap)),
                 (all_long + RECORD_WEIGHT * self.overall) / (all_count + RECORD_WEIGHT),
                 np.log1p(np.minimum(all_count, cap))]
        return np.column_stack([self.base] + extra).astype(np.float32)
