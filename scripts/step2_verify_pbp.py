# quick check that nba api still works
import json
import time
from pathlib import Path

import pandas as pd

from nba_api.stats.endpoints import (
    LeagueGameFinder,
    PlayByPlayV2,
    PlayByPlayV3,
    ScoreboardV3,
)
from nba_api.live.nba.endpoints import playbyplay as live_pbp
from nba_api.live.nba.endpoints import scoreboard as live_scoreboard

OUT = Path("data/raw/step2_probe")
OUT.mkdir(parents=True, exist_ok=True)


def save_df(name, df):
    path = OUT / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"saved {path} shape={df.shape}")


def try_endpoint(label, fn):
    print(f"\n=== {label} ===")
    try:
        result = fn()
        print("OK")
        return result
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}")
        return None


def main():
    season = "2023-24"
    time.sleep(1)

    finder = LeagueGameFinder(
        season_nullable=season,
        season_type_nullable="Regular Season",
        league_id_nullable="00",
    )
    games = finder.get_data_frames()[0]
    save_df("league_game_finder_sample", games.head(20))

    # pick a finished game with a normal game id
    games = games.sort_values("GAME_DATE")
    row = games.iloc[len(games) // 2]
    game_id = str(row["GAME_ID"])
    print(f"\nSample game_id={game_id} date={row['GAME_DATE']} matchup={row['MATCHUP']}")

    time.sleep(1)

    def fetch_v3():
        pbp = PlayByPlayV3(game_id=game_id, timeout=60)
        df = pbp.play_by_play.get_data_frame()
        save_df(f"pbp_v3_{game_id}", df)
        return df

    def fetch_v2():
        pbp = PlayByPlayV2(game_id=game_id, timeout=60)
        df = pbp.play_by_play.get_data_frame()
        save_df(f"pbp_v2_{game_id}", df)
        return df

    df_v2 = try_endpoint("PlayByPlayV2", fetch_v2)
    time.sleep(1)
    df_v3 = try_endpoint("PlayByPlayV3", fetch_v3)

    # get all games on that day
    game_date = pd.to_datetime(row["GAME_DATE"]).strftime("%Y-%m-%d")
    time.sleep(1)

    def fetch_scoreboard_v3():
        sb = ScoreboardV3(game_date=game_date, league_id="00")
        dfs = sb.get_data_frames()
        for i, df in enumerate(dfs):
            save_df(f"scoreboard_v3_{game_date}_table{i}", df)
        return dfs

    try_endpoint("ScoreboardV3", fetch_scoreboard_v3)

    time.sleep(1)

    def fetch_live_scoreboard():
        board = live_scoreboard.ScoreBoard()
        data = board.get_dict()
        path = OUT / "live_scoreboard.json"
        path.write_text(json.dumps(data, indent=2)[:50000], encoding="utf-8")
        print(f"saved {path} (truncated if huge)")
        return data

    def fetch_live_pbp():
        lp = live_pbp.PlayByPlay(game_id=game_id)
        data = lp.get_dict()
        path = OUT / f"live_pbp_{game_id}.json"
        path.write_text(json.dumps(data, indent=2)[:50000], encoding="utf-8")
        print(f"saved {path} (truncated if huge)")
        return data

    try_endpoint("live.ScoreBoard", fetch_live_scoreboard)
    time.sleep(1)
    try_endpoint(f"live.PlayByPlay historical id {game_id}", fetch_live_pbp)

    summary = {
        "game_id": game_id,
        "game_date": game_date,
        "matchup": row["MATCHUP"],
        "v2_rows": len(df_v2) if df_v2 is not None else None,
        "v3_rows": len(df_v3) if df_v3 is not None else None,
        "v3_columns": list(df_v3.columns) if df_v3 is not None and len(df_v3) else [],
    }
    summary_path = OUT / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {summary_path}")
    if df_v3 is not None and len(df_v3):
        print("\nPlayByPlayV3 columns:")
        for col in df_v3.columns:
            print(f"  - {col}")
        print("\nFirst 3 rows (selected cols):")
        cols = [c for c in [
            "period", "clock", "scoreHome", "scoreAway", "actionType",
            "subType", "description", "teamTricode",
        ] if c in df_v3.columns]
        print(df_v3[cols].head(3).to_string(index=False))
        print("\nLast 3 rows (selected cols):")
        print(df_v3[cols].tail(3).to_string(index=False))


if __name__ == "__main__":
    main()