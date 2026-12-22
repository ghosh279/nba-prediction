from pathlib import Path

import pandas as pd

from src.elo import build_elo_history
from src.ingame_features import add_ingame_features
from src.pregame_features import add_rest_features
from src.seasons import PBP_SEASONS, RESULTS_SEASONS


def load_all_games(data_dir="data"):
    frames = []
    base = Path(data_dir) / "processed" / "games"
    for season in RESULTS_SEASONS:
        path = base / f"season={season}" / "games.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        raise FileNotFoundError("No games parquet found. Run build_all_seasons first.")
    return pd.concat(frames, ignore_index=True)


def load_events_seasons(seasons, data_dir="data"):
    frames = []
    for season in seasons:
        path = Path(data_dir) / "processed" / "pbp" / f"season={season}" / "events.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        raise FileNotFoundError("No events parquet found for seasons: " + ", ".join(seasons))
    return pd.concat(frames, ignore_index=True)


def build_modeling_table(data_dir="data", use_cache=True):
    cache_path = Path(data_dir) / "processed" / "modeling_table.parquet"
    games = load_all_games(data_dir)

    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path), games

    events = load_events_seasons(PBP_SEASONS, data_dir=data_dir)

    # elo and rest use only games before this one
    elo_df = build_elo_history(games)
    rest_df = add_rest_features(games)

    game_features = rest_df.merge(elo_df, on="game_id", how="left")
    game_features = game_features[
        [
            "game_id",
            "home_rest_days",
            "away_rest_days",
            "home_b2b",
            "away_b2b",
            "home_elo_pre",
            "away_elo_pre",
            "elo_diff_home",
            "elo_home_win_prob",
        ]
    ]

    df = events.merge(game_features, on="game_id", how="left")
    df = add_ingame_features(df)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)

    return df, games