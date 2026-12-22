# download and clean every season
import argparse
from pathlib import Path

import pandas as pd

from src.build_season import parse_downloaded_games, write_processed_parquet
from src.games import get_regular_season_games
from src.pbp_download import download_season
from src.quality import run_quality_checks, save_quality_report
from src.seasons import PBP_SEASONS, RESULTS_SEASONS


def ensure_games_table(base_dir, season, pause=1.0):
    path = base_dir / "processed" / "games" / f"season={season}" / "games.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        return pd.read_parquet(path)

    games_df = get_regular_season_games(season, pause=pause)
    games_df.to_parquet(path, index=False)
    return games_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--pause", type=float, default=1.0)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    base_dir = Path(args.data_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    for season in RESULTS_SEASONS:
        games_df = ensure_games_table(base_dir, season, pause=args.pause)
        print(f"{season} results: {len(games_df)} games")

    if not args.skip_download:
        for season in PBP_SEASONS:
            games_df = ensure_games_table(base_dir, season, pause=0)
            game_ids = games_df["game_id"].tolist()
            status = download_season(str(base_dir), season, game_ids, pause=args.pause)
            print(f"{season} download:", status)

    for season in PBP_SEASONS:
        games_df = pd.read_parquet(
            base_dir / "processed" / "games" / f"season={season}" / "games.parquet"
        )
        events_df = parse_downloaded_games(str(base_dir), games_df)
        out_path = write_processed_parquet(events_df, str(base_dir), season)
        report, mismatch = run_quality_checks(events_df, games_df)
        save_quality_report(
            report,
            mismatch,
            base_dir / "processed" / "pbp" / f"season={season}" / "quality_report.json",
        )
        print(f"{season} events: {len(events_df)} -> {out_path}")
        print(f"{season} quality:", report)


if __name__ == "__main__":
    main()