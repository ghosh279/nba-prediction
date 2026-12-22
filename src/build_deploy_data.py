# make small files for the streamlit app
from pathlib import Path

import pandas as pd

from src.elo import run_elo
from src.seasons import TEST_SEASONS


def build_replay_sample(events_df, n_games=40):
    # random test games so the demo is not mostly overtime
    test_events = events_df[events_df["season"].isin(TEST_SEASONS)]
    game_ids = test_events["game_id"].drop_duplicates()
    games = game_ids.sample(n=min(n_games, len(game_ids)), random_state=42)
    sample = events_df[events_df["game_id"].isin(games)].copy()
    cols = [
        "game_id",
        "season",
        "actionId",
        "period",
        "clock",
        "clock_seconds",
        "seconds_remaining_game",
        "game_elapsed",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "margin",
        "margin_scaled",
        "scoring_run_5min",
        "home_win",
        "elo_diff_home",
        "elo_home_win_prob",
        "home_rest_days",
        "away_rest_days",
        "home_b2b",
        "away_b2b",
        "description",
    ]
    cols = [c for c in cols if c in sample.columns]
    return sample[cols]


def build_team_elo_snapshot(games_df):
    # one row per team with its rating after its last game
    _, ratings = run_elo(games_df)
    latest = games_df[games_df["season"] == games_df["season"].max()]
    teams = latest[["home_team_id", "home_team"]].drop_duplicates("home_team_id")
    teams = teams.rename(columns={"home_team_id": "team_id", "home_team": "team"})
    teams["elo"] = teams["team_id"].map(ratings)
    teams["season"] = latest["season"].iloc[0]
    teams["as_of_date"] = latest["game_date"].max()
    return teams.sort_values("elo", ascending=False).reset_index(drop=True)


def main():
    base = Path("data")
    modeling_path = base / "processed" / "modeling_table.parquet"
    out_dir = base / "deploy"
    out_dir.mkdir(parents=True, exist_ok=True)

    events = pd.read_parquet(modeling_path)
    games = pd.read_parquet(base / "processed" / "games" / "season=2025-26" / "games.parquet")

    all_games = []
    for p in (base / "processed" / "games").glob("season=*/games.parquet"):
        all_games.append(pd.read_parquet(p))
    all_games = pd.concat(all_games, ignore_index=True)

    replay = build_replay_sample(events)
    replay.to_parquet(out_dir / "replay_sample.parquet", index=False)

    schedule = games[["game_id", "game_date", "home_team", "away_team", "home_win"]]
    schedule.to_parquet(out_dir / "test_schedule.parquet", index=False)

    elo_snap = build_team_elo_snapshot(all_games)
    elo_snap.to_parquet(out_dir / "team_elo_snapshot.parquet", index=False)

    print(f"Wrote deploy files to {out_dir}")


if __name__ == "__main__":
    main()