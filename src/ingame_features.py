import numpy as np
import pandas as pd

from src.pbp_parse import REG_PERIOD_SECONDS, OT_PERIOD_SECONDS


def game_elapsed_seconds(period, clock_seconds):
    if pd.isna(period) or pd.isna(clock_seconds):
        return np.nan

    period = int(period)
    clock_seconds = float(clock_seconds)

    if period <= 4:
        return (period - 1) * REG_PERIOD_SECONDS + (REG_PERIOD_SECONDS - clock_seconds)

    reg = 4 * REG_PERIOD_SECONDS
    ot_done = (period - 5) * OT_PERIOD_SECONDS
    return reg + ot_done + (OT_PERIOD_SECONDS - clock_seconds)


def _scoring_run_one_game(game_df):
    g = game_df.sort_values("actionId")
    elapsed = g["game_elapsed"].to_numpy()
    margins = g["margin"].to_numpy()
    change = np.zeros(len(g))

    for i in range(len(g)):
        # margin change since about 5 min of game clock ago
        j = np.searchsorted(elapsed, elapsed[i] - 300, side="right") - 1
        if j < 0:
            change[i] = 0.0
        else:
            change[i] = margins[i] - margins[j]

    out = g.copy()
    out["scoring_run_5min"] = change
    return out


def add_ingame_features(events_df):
    df = events_df.copy()

    period = df["period"].astype(float).to_numpy()
    clock = df["clock_seconds"].to_numpy()
    ot_elapsed = (
        4 * REG_PERIOD_SECONDS
        + (period - 5) * OT_PERIOD_SECONDS
        + (OT_PERIOD_SECONDS - clock)
    )
    reg_elapsed = (period - 1) * REG_PERIOD_SECONDS + (REG_PERIOD_SECONDS - clock)
    df["game_elapsed"] = np.where(period <= 4, reg_elapsed, ot_elapsed)

    # big lead matters less with lots of time left
    df["margin_scaled"] = df["margin"] / np.sqrt(df["seconds_remaining_game"] + 1.0)

    parts = []
    for _, game_df in df.groupby("game_id", sort=False):
        parts.append(_scoring_run_one_game(game_df))

    return pd.concat(parts).sort_index()