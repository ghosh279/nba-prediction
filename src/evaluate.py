import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss


TIME_BUCKETS = [
    (0, 120, "0-2 min left"),
    (120, 360, "2-6 min left"),
    (360, 720, "6-12 min left"),
    (720, 1440, "12-24 min left"),
    (1440, 2881, "24-48 min left"),
]


def add_time_bucket(df):
    out = df.copy()
    labels = []

    for seconds_left, _, label in TIME_BUCKETS:
        labels.append(label)

    bucket = np.empty(len(out), dtype=object)
    secs = out["seconds_remaining_game"].to_numpy()

    for low, high, label in TIME_BUCKETS:
        mask = (secs >= low) & (secs < high)
        bucket[mask] = label

    out["time_bucket"] = bucket
    out.loc[out["seconds_remaining_game"].isna(), "time_bucket"] = np.nan
    return out


def metrics_for_frame(df, proba_col, label_col="home_win"):
    y = df[label_col].astype(int)
    p = df[proba_col].clip(1e-6, 1 - 1e-6)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
    }


def metrics_by_time_bucket(df, proba_col):
    df = add_time_bucket(df)
    df = df[df["time_bucket"].notna()].copy()
    rows = []
    for low, high, label in TIME_BUCKETS:
        part = df[df["time_bucket"] == label]
        if len(part) == 0:
            continue
        m = metrics_for_frame(part, proba_col)
        rows.append({"time_bucket": label, "rows": len(part), **m})
    if not rows:
        return pd.DataFrame(columns=["time_bucket", "rows", "brier", "log_loss"])
    return pd.DataFrame(rows)


def reliability_table(df, proba_col, n_bins=10):
    part = df[[proba_col, "home_win"]].dropna().copy()
    part["bin"] = pd.qcut(part[proba_col], q=n_bins, duplicates="drop")
    out = part.groupby("bin", observed=True).agg(
        avg_pred=(proba_col, "mean"),
        actual_rate=("home_win", "mean"),
        count=("home_win", "size"),
    ).reset_index()
    return out


def bootstrap_brier_scores(df, proba_col, n_boot=300, seed=42):
    # add up squared error once per game so each draw is fast
    p = df[proba_col].clip(1e-6, 1 - 1e-6)
    sq_error = (p - df["home_win"].astype(int)) ** 2
    per_game = sq_error.groupby(df["game_id"], sort=False).agg(["sum", "size"])
    error_sum = per_game["sum"].to_numpy()
    row_count = per_game["size"].to_numpy()

    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        # resample whole games not single rows
        pick = rng.choice(len(per_game), size=len(per_game), replace=True)
        scores.append(error_sum[pick].sum() / row_count[pick].sum())
    return np.array(scores)


def game_cluster_bootstrap_ci(df, proba_col, n_boot=300, seed=42):
    scores = bootstrap_brier_scores(df, proba_col, n_boot, seed)
    low, high = np.percentile(scores, [2.5, 97.5])
    return {
        "brier_mean": float(np.mean(scores)),
        "brier_ci_low": float(low),
        "brier_ci_high": float(high),
    }


def brier_diff_ci(df, col_a, col_b, n_boot=2000, seed=42):
    # same seed means both models are scored on the same sampled games
    a = bootstrap_brier_scores(df, col_a, n_boot, seed)
    b = bootstrap_brier_scores(df, col_b, n_boot, seed)
    diff = a - b
    low, high = np.percentile(diff, [2.5, 97.5])
    return {
        "brier_diff_mean": float(np.mean(diff)),
        "brier_diff_ci_low": float(low),
        "brier_diff_ci_high": float(high),
    }