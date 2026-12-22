# time each step and compare full data vs 30 second data
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import pandas as pd

from src.dataset import build_modeling_table
from src.evaluate import game_cluster_bootstrap_ci, metrics_by_time_bucket, metrics_for_frame
from src.seasons import CALIBRATE_SEASONS, TEST_SEASONS, TRAIN_SEASONS
from src.subsample import subsample_train_rows
from src.train_pipeline import (
    FEATURES,
    add_elo_pred,
    add_home_rate_pred,
    apply_calibrator,
    fit_calibrator,
    fit_logistic_baseline,
    predict_logistic,
    season_mask,
)

FULL_METRICS_PATH = Path("data/results/test_metrics.json")


def train_lgbm_and_eval(train_df, cal_df, test_df, train_games):
    timings = {}
    t0 = time.perf_counter()

    test_df = test_df.copy()
    test_df, _ = add_home_rate_pred(train_games, test_df)
    test_df = add_elo_pred(test_df)

    logit_model, x_cols = fit_logistic_baseline(train_df)
    test_df["pred_logistic"] = predict_logistic(logit_model, x_cols, test_df)
    timings["logistic_fit"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    lgbm = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
    )
    print("fitting lightgbm", len(train_df), flush=True)
    lgbm.fit(train_df[FEATURES], train_df["home_win"])
    timings["lgbm_fit"] = time.perf_counter() - t1
    print(f"lgbm_fit seconds {timings['lgbm_fit']:.1f}", flush=True)

    t2 = time.perf_counter()
    cal_df = cal_df.copy()
    cal_df["pred_lgbm_raw"] = lgbm.predict_proba(cal_df[FEATURES])[:, 1]
    calibrator = fit_calibrator(
        cal_df["pred_lgbm_raw"].to_numpy(),
        cal_df["home_win"].astype(int).to_numpy(),
    )
    timings["calibration"] = time.perf_counter() - t2

    t3 = time.perf_counter()
    test_df["pred_lgbm_raw"] = lgbm.predict_proba(test_df[FEATURES])[:, 1]
    test_df["pred_lgbm"] = apply_calibrator(
        calibrator, test_df["pred_lgbm_raw"].to_numpy()
    )
    timings["test_predict"] = time.perf_counter() - t3

    t4 = time.perf_counter()
    boot_lgbm = game_cluster_bootstrap_ci(test_df, "pred_lgbm", n_boot=50)
    boot_log = game_cluster_bootstrap_ci(test_df, "pred_logistic", n_boot=50)
    timings["bootstrap_50_each"] = time.perf_counter() - t4

    t5 = time.perf_counter()
    bucket = metrics_by_time_bucket(test_df, "pred_lgbm")
    timings["time_buckets"] = time.perf_counter() - t5

    metrics = {
        "lgbm_calibrated": metrics_for_frame(test_df, "pred_lgbm"),
        "logistic": metrics_for_frame(test_df, "pred_logistic"),
        "lgbm_bootstrap": boot_lgbm,
        "logistic_bootstrap": boot_log,
    }

    return metrics, bucket, timings, lgbm, logit_model, calibrator, test_df


def main():
    df, games = build_modeling_table(data_dir="data", use_cache=True)

    train_df = df[season_mask(df, TRAIN_SEASONS)].copy()
    cal_df = df[season_mask(df, CALIBRATE_SEASONS)].copy()
    test_df = df[season_mask(df, TEST_SEASONS)].copy()
    train_games = games[season_mask(games, TRAIN_SEASONS)]

    print(f"train rows full {len(train_df)} test rows {len(test_df)}", flush=True)

    train_sub = subsample_train_rows(train_df, step_seconds=30)
    print(f"train rows subsample 30s {len(train_sub)}", flush=True)

    sub_metrics, bucket_sub, timings_sub, _, _, _, _ = train_lgbm_and_eval(
        train_sub, cal_df, test_df, train_games
    )

    report = {
        "profile_subsample_train_seconds": timings_sub,
        "subsample_train_rows": len(train_sub),
        "full_train_rows": len(train_df),
        "subsample_test_brier_lgbm": sub_metrics["lgbm_calibrated"]["brier"],
        "subsample_test_brier_logistic": sub_metrics["logistic"]["brier"],
        "full_run_test_brier_lgbm_from_file": None,
        "bootstrap_subsample_50_games": {
            "lgbm": sub_metrics["lgbm_bootstrap"],
            "logistic": sub_metrics["logistic_bootstrap"],
        },
        "time_bucket_brier_lgbm_subsample_train": bucket_sub.to_dict(orient="records"),
    }

    if FULL_METRICS_PATH.exists():
        full = json.loads(FULL_METRICS_PATH.read_text(encoding="utf-8"))
        report["full_run_test_brier_lgbm_from_file"] = full["lgbm_calibrated"]["brier"]
        report["full_run_test_brier_logistic_from_file"] = full["logistic"]["brier"]
        report["full_run_bootstrap_200"] = {
            "lgbm": {
                "brier_mean": full["lgbm_calibrated"]["brier_mean"],
                "brier_ci_low": full["lgbm_calibrated"]["brier_ci_low"],
                "brier_ci_high": full["lgbm_calibrated"]["brier_ci_high"],
            },
            "logistic": {
                "brier_mean": full["logistic"]["brier_mean"],
                "brier_ci_low": full["logistic"]["brier_ci_low"],
                "brier_ci_high": full["logistic"]["brier_ci_high"],
            },
        }

    out = Path("data/results/profile_subsample_report.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    # models are saved by train_pipeline so this script never overwrites them

    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()