# check play by play works for a few games each season
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.games import get_regular_season_games
from src.http_client import fetch_pbp_v3
from src.seasons import ELO_WARMUP_SEASONS, LIVE_HOLDOUT_SEASON, PBP_SEASONS

OUT = Path("data/reports")
OUT.mkdir(parents=True, exist_ok=True)


def sample_game_ids(games_df, n=8):
    # pick games across the season to find missing data
    if len(games_df) <= n:
        return games_df["game_id"].tolist()

    picks = []
    picks.append(games_df.iloc[0]["game_id"])
    picks.append(games_df.iloc[1]["game_id"])
    picks.append(games_df.iloc[len(games_df) // 2]["game_id"])
    picks.append(games_df.iloc[-2]["game_id"])
    picks.append(games_df.iloc[-1]["game_id"])

    step = max(1, len(games_df) // (n - len(picks)))
    for i in range(0, len(games_df), step):
        gid = games_df.iloc[i]["game_id"]
        if gid not in picks:
            picks.append(gid)
        if len(picks) >= n:
            break

    return picks[:n]


def probe_pbp_season(season, pause=1.0):
    games_df = get_regular_season_games(season, pause=pause)
    sample_ids = sample_game_ids(games_df)

    rows = []
    for game_id in sample_ids:
        try:
            df, _ = fetch_pbp_v3(game_id, pause=pause)
            rows.append(
                {
                    "game_id": game_id,
                    "ok": True,
                    "event_rows": len(df),
                    "error": "",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "game_id": game_id,
                    "ok": False,
                    "event_rows": 0,
                    "error": str(exc)[:200],
                }
            )

    sample = pd.DataFrame(rows)
    ok_rate = sample["ok"].mean() if len(sample) else 0.0
    empty = int((sample["event_rows"] == 0).sum())

    return {
        "season": season,
        "games_on_schedule": int(len(games_df)),
        "sample_size": int(len(sample)),
        "sample_ok_rate": round(float(ok_rate), 3),
        "sample_empty_pbp": empty,
        "median_sample_events": int(sample.loc[sample["ok"], "event_rows"].median())
        if sample["ok"].any()
        else 0,
        "failed_game_ids": sample.loc[~sample["ok"], "game_id"].tolist(),
    }


def main():
    report = {
        "elo_warmup_results_only": [],
        "pbp_seasons": [],
        "live_holdout_note": LIVE_HOLDOUT_SEASON,
    }

    for season in ELO_WARMUP_SEASONS:
        time.sleep(1)
        games_df = get_regular_season_games(season, pause=1.0)
        report["elo_warmup_results_only"].append(
            {
                "season": season,
                "games_on_schedule": int(len(games_df)),
                "pbp_required": False,
            }
        )

    for season in PBP_SEASONS:
        print(f"Probing PBP for {season}...")
        report["pbp_seasons"].append(probe_pbp_season(season, pause=1.0))

    out_path = OUT / "season_pbp_probe.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()