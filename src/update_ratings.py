# get this seasons results and update the team elo ratings for the app
from datetime import date
from pathlib import Path

import pandas as pd

from src.build_deploy_data import build_team_elo_snapshot
from src.dataset import load_all_games
from src.games import get_regular_season_games
from src.seasons import LIVE_HOLDOUT_SEASON


def main():
    current = get_regular_season_games(LIVE_HOLDOUT_SEASON)

    # skip today because games may not be finished
    current = current[current["game_date"] < date.today().isoformat()]

    # this season is only for ratings and never for training
    games = pd.concat([load_all_games(), current], ignore_index=True)
    elo = build_team_elo_snapshot(games)

    out_path = Path("data") / "deploy" / "team_elo_snapshot.parquet"
    elo.to_parquet(out_path, index=False)
    print(f"{len(current)} games this season, ratings through {elo['as_of_date'].iloc[0]}")
    print(elo[["team", "elo"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
