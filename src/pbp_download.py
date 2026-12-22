import json
from pathlib import Path

import pandas as pd

from src.http_client import fetch_pbp_v3


def raw_json_path(base_dir, season, game_id):
    return Path(base_dir) / "raw" / "pbp" / f"season={season}" / f"{game_id}.json"


def raw_df_path(base_dir, season, game_id):
    return Path(base_dir) / "raw" / "pbp" / f"season={season}" / f"{game_id}.parquet"


def is_downloaded(base_dir, season, game_id):
    json_path = raw_json_path(base_dir, season, game_id)
    parquet_path = raw_df_path(base_dir, season, game_id)
    if not (json_path.exists() and parquet_path.exists()):
        return False
    try:
        pd.read_parquet(parquet_path)
        return True
    except Exception:
        return False


def load_cached_pbp(base_dir, season, game_id):
    path = raw_df_path(base_dir, season, game_id)
    return pd.read_parquet(path)


def download_one_game(base_dir, season, game_id, pause=1.0):
    # skip if cached already so download can resume
    if is_downloaded(base_dir, season, game_id):
        return "skipped", load_cached_pbp(base_dir, season, game_id)

    df, raw_json = fetch_pbp_v3(game_id, pause=pause)

    json_path = raw_json_path(base_dir, season, game_id)
    parquet_path = raw_df_path(base_dir, season, game_id)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(raw_json), encoding="utf-8")
    df.to_parquet(parquet_path, index=False)

    return "downloaded", df


def download_season(base_dir, season, game_ids, pause=1.0, progress_every=25):
    status = {"downloaded": 0, "skipped": 0, "failed": []}

    for i, game_id in enumerate(game_ids, start=1):
        try:
            result, _ = download_one_game(base_dir, season, game_id, pause=pause)
            status[result] += 1
        except Exception as exc:
            status["failed"].append({"game_id": game_id, "error": str(exc)})

        if i % progress_every == 0:
            print(
                f"[{season}] {i}/{len(game_ids)} "
                f"downloaded={status['downloaded']} skipped={status['skipped']} "
                f"failed={len(status['failed'])}"
            )

    return status