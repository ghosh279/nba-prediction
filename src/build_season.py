import argparse
from pathlib import Path

import pandas as pd

from src.games import get_regular_season_games
from src.pbp_download import download_season, is_downloaded
from src.pbp_parse import load_and_parse_game
from src.quality import run_quality_checks, save_quality_report


def parse_downloaded_games(base_dir, games_df):
    frames = []

    for row in games_df.itertuples(index=False):
        game_info = row._asdict()
        if not is_downloaded(base_dir, game_info["season"], game_info["game_id"]):
            continue

        try:
            frames.append(load_and_parse_game(base_dir, game_info))
        except Exception:
            # skip bad files keep going
            continue

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def write_processed_parquet(events_df, base_dir, season):
    out_dir = Path(base_dir) / "processed" / "pbp" / f"season={season}"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "events.parquet"
    events_df.to_parquet(out_path, index=False)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Download and parse one NBA season of PBP.")
    parser.add_argument("--season", default="2023-24")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--pause", type=float, default=1.0)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    base_dir = Path(args.data_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    games_path = base_dir / "processed" / "games" / f"season={args.season}" / "games.parquet"
    games_path.parent.mkdir(parents=True, exist_ok=True)

    if games_path.exists():
        games_df = pd.read_parquet(games_path)
    else:
        games_df = get_regular_season_games(args.season, pause=args.pause)
        games_df.to_parquet(games_path, index=False)

    print(f"Games on schedule: {len(games_df)}")

    if not args.skip_download:
        game_ids = games_df["game_id"].tolist()
        status = download_season(str(base_dir), args.season, game_ids, pause=args.pause)
        print("Download status:", status)

    events_df = parse_downloaded_games(str(base_dir), games_df)
    print(f"Parsed event rows: {len(events_df)}")

    out_path = write_processed_parquet(events_df, str(base_dir), args.season)
    print(f"Wrote {out_path}")

    report, mismatch_sample = run_quality_checks(events_df, games_df)
    report_path = save_quality_report(
        report,
        mismatch_sample,
        base_dir / "processed" / "pbp" / f"season={args.season}" / "quality_report.json",
    )
    print(f"Wrote {report_path}")
    print("Quality report:", report)


if __name__ == "__main__":
    main()