"""The models that are not neural networks.

Each function takes an Inputs object and returns one number per row: the predicted chance of a long pause.
"""
import math

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from features import finished_pauses, tool_ids, user_weights

LOCAL_MINIMUM = 100   # model 1 trusts a table with more records than this
FIRST_FIT = 50        # model 7 is first fitted after this many finished pauses
TREE_DEFAULT = {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 31}


def tool_or_not(inputs):
    """Model 0: two numbers, the long rate with and without a tool call."""
    no_tool = inputs.table["n_tools"].to_numpy() == 0
    fit = inputs.fit & inputs.counted
    return np.where(no_tool, inputs.y[fit & no_tool].mean(), inputs.y[fit & ~no_tool].mean())


def local_table(inputs, threshold_s=5):
    """Model 1: this user's own rate for the tool, else for all tools, else a fixed default."""
    count, long, all_count, all_long = inputs.record.T
    default = math.exp(-threshold_s)
    overall = np.where(all_count > LOCAL_MINIMUM, all_long / np.maximum(all_count, 1), default)
    return np.where(count > LOCAL_MINIMUM, long / np.maximum(count, 1), overall)


def tool_table(inputs):
    """Model 2: other users' long rate for this tool."""
    return inputs.tool_rate


def new_trees(settings):
    s = {**TREE_DEFAULT, **settings}
    return HistGradientBoostingClassifier(max_iter=s["max_iter"], learning_rate=s["learning_rate"],
                                          max_leaf_nodes=s["max_leaf_nodes"], categorical_features=[0],
                                          early_stopping=False, random_state=0)


def trees(inputs, X, settings):
    """Models 3 and 5: boosted trees fitted on the fit users."""
    fit = inputs.fit & inputs.counted
    Z = np.column_stack([inputs.tool, X])
    weight = user_weights(inputs.users, fit)[fit] if settings.get("user_weights") else None
    return new_trees(settings).fit(Z[fit], inputs.y[fit], sample_weight=weight).predict_proba(Z)[:, 1]


def local_trees(inputs, settings, users):
    """Model 7: the trees of model 3, fitted only on this user's own finished pauses."""
    result = np.full(len(inputs.y), np.nan)
    start, end = inputs.table["start_ms"].to_numpy(), inputs.table["end_ms"].to_numpy()
    tools = inputs.table["tool"].to_numpy()
    for user in users:
        rows = np.flatnonzero(inputs.users == user)
        order, done = finished_pauses(start[rows], end[rows], inputs.counted[rows])
        past = rows[order]
        long_so_far = np.concatenate([[0], np.cumsum(inputs.y[past])])
        result[rows] = (long_so_far[done] + 1) / (done + 2)
        size = FIRST_FIT
        while size <= done.max():
            train, now = past[:size], rows[(done >= size) & (done < 2 * size)]
            if len(now) and 0 < inputs.y[train].sum() < size:
                ids = tool_ids(tools[rows], tools[train])
                Z = np.zeros((len(inputs.y), 1 + inputs.base.shape[1]))
                Z[rows] = np.column_stack([ids, inputs.base[rows]])
                result[now] = new_trees(settings).fit(Z[train], inputs.y[train]).predict_proba(Z[now])[:, 1]
            size *= 2
    return result
