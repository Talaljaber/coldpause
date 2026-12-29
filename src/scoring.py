"""All scores, computed in one place so that every model is judged the same way."""
import numpy as np
from sklearn.metrics import average_precision_score, log_loss, precision_recall_fscore_support

MIN_PAUSES = 200   # users with fewer counted pauses are left out of the per-user average
BUCKETS = {"first_50": (0, 50), "50_to_200": (50, 200), "200_to_1000": (200, 1000), "over_1000": (1000, 10**9)}


def pr_auc(y, p):
    return float(average_precision_score(y, p)) if 0 < y.sum() else float("nan")


def scores(y, p, users, big_users):
    """Scores on one set of rows. Accuracy, precision, recall and F1 call a pause long when p > 0.5."""
    guess = (p > 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, guess, average="binary", zero_division=0)
    per_user = [pr_auc(y[users == u], p[users == u]) for u in big_users]
    usable = [v for v in per_user if not np.isnan(v)]
    return {
        "pauses": len(y), "long_rate": float(y.mean()),
        "user_pr_auc": float(np.mean(usable)) if usable else float("nan"), "users_in_average": len(usable),
        "pr_auc": pr_auc(y, p),
        "accuracy": float((guess == y).mean()), "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "log_loss": float(log_loss(y, np.clip(p, 1e-3, 1 - 1e-3), labels=[0, 1])),
    }


def score_all(table, y, p):
    """Scores on all pauses, by tool call, and by position in the user's history. Counted pauses only."""
    keep = table["counted"].to_numpy() == 1
    if np.isnan(p[keep]).any():
        raise ValueError("a counted pause has no prediction")
    table, y, p = table[keep], y[keep], p[keep]
    users, position = table["user"].to_numpy(), table["user_pos"].to_numpy()
    names, sizes = np.unique(users, return_counts=True)
    big = names[sizes >= MIN_PAUSES]
    tool = table["n_tools"].to_numpy() > 0
    parts = {"all": np.ones(len(y), bool), "after_tool": tool, "after_no_tool": ~tool}
    parts |= {name: (position >= low) & (position < high) for name, (low, high) in BUCKETS.items()}
    return {name: scores(y[rows], p[rows], users[rows], big) for name, rows in parts.items()}
