import json
from pathlib import Path

import pandas as pd


def run_quality_checks(events_df, games_df):
    # simple data checks to run after each build
    report = {}

    report["games_in_schedule"] = int(len(games_df))
    report["games_in_events"] = int(events_df["game_id"].nunique())
    report["event_rows"] = int(len(events_df))
    report["avg_events_per_game"] = round(
        len(events_df) / max(events_df["game_id"].nunique(), 1), 1
    )

    report["pct_rows_bad_clock"] = round(
        100 * events_df["clock_seconds"].isna().mean(), 2
    )

    dup_action_id = (
        events_df.groupby("game_id")["actionId"]
        .apply(lambda s: int(s.duplicated().sum()))
        .sum()
    )
    report["duplicate_action_id_rows"] = int(dup_action_id)

    report["pct_rows_null_margin"] = round(100 * events_df["margin"].isna().mean(), 2)

    finals = (
        events_df.sort_values(["game_id", "actionId"])
        .groupby("game_id")
        .tail(1)
        .merge(games_df, on="game_id", how="left")
    )
    score_mismatch = finals[
        (finals["home_score"] != finals["home_pts"])
        | (finals["away_score"] != finals["away_pts"])
    ]
    report["games_final_score_mismatch"] = int(len(score_mismatch))

    # total score should almost never go down
    ordered = events_df.sort_values(["game_id", "actionId"])
    total = ordered["home_score"] + ordered["away_score"]
    change = total.groupby(ordered["game_id"]).diff()
    report["rows_score_goes_down"] = int((change < 0).sum())

    report["rows_impossible_clock"] = int(
        ((events_df["clock_seconds"] < 0) | (events_df["clock_seconds"] > 12 * 60)).sum()
    )

    max_period = events_df.groupby("game_id")["period"].max()
    report["ot_games"] = int((max_period > 4).sum())

    return report, score_mismatch.head(10)


def save_quality_report(report, mismatch_sample, out_path):
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if len(mismatch_sample) > 0:
        mismatch_path = path.parent / "score_mismatch_sample.csv"
        mismatch_sample.to_csv(mismatch_path, index=False)

    return path