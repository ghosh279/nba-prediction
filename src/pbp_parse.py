import re
from pathlib import Path

import numpy as np
import pandas as pd

REG_PERIOD_SECONDS = 12 * 60
OT_PERIOD_SECONDS = 5 * 60

CLOCK_PATTERN = re.compile(r"^PT(?:(\d+)M)?([\d.]+)S$")


def parse_clock_to_seconds(clock_value):
    if pd.isna(clock_value):
        return np.nan

    match = CLOCK_PATTERN.match(str(clock_value).strip())
    if not match:
        return np.nan

    minutes = int(match.group(1) or 0)
    seconds = float(match.group(2))
    return minutes * 60 + seconds


def seconds_remaining_in_game(period, clock_seconds):
    if pd.isna(period) or pd.isna(clock_seconds):
        return np.nan

    period = int(period)
    clock_seconds = float(clock_seconds)

    if period <= 4:
        return (4 - period) * REG_PERIOD_SECONDS + clock_seconds

    # ot rows only time left in this ot period
    return clock_seconds


def parse_game_pbp(events, game_info):
    df = events.copy()
    df["game_id"] = game_info["game_id"]
    df["season"] = game_info["season"]
    df["home_team_id"] = game_info["home_team_id"]
    df["away_team_id"] = game_info["away_team_id"]
    df["home_team"] = game_info["home_team"]
    df["away_team"] = game_info["away_team"]
    df["home_win"] = game_info["home_win"]

    # actionNumber can be out of order and that leaks later scores
    df = df.sort_values("actionId").reset_index(drop=True)

    df["clock_seconds"] = df["clock"].map(parse_clock_to_seconds)
    df["seconds_remaining_game"] = df.apply(
        lambda row: seconds_remaining_in_game(row["period"], row["clock_seconds"]),
        axis=1,
    )

    # api skips score on many rows so forward fill
    df["home_score"] = pd.to_numeric(df["scoreHome"], errors="coerce").ffill().fillna(0)
    df["away_score"] = pd.to_numeric(df["scoreAway"], errors="coerce").ffill().fillna(0)
    df["margin"] = df["home_score"] - df["away_score"]

    return df


def load_and_parse_game(base_dir, game_info):
    path = (
        Path(base_dir)
        / "raw"
        / "pbp"
        / f"season={game_info['season']}"
        / f"{game_info['game_id']}.parquet"
    )
    events = pd.read_parquet(path)
    return parse_game_pbp(events, game_info)