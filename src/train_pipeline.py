import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.dataset import build_modeling_table
from src.evaluate import (
    TIME_BUCKETS,
    add_time_bucket,
    brier_diff_ci,
    game_cluster_bootstrap_ci,
    metrics_by_time_bucket,
    metrics_for_frame,
    reliability_table,
)
from src.predict import FEATURES, apply_calibrator, predict_logistic
from src.seasons import CALIBRATE_SEASONS, TEST_SEASONS, TRAIN_SEASONS


def season_mask(df, seasons):
    return df["season"].isin(seasons)


def add_home_rate_pred(train_games, df):
    rate = float(train_games["home_win"].mean())
    out = df.copy()
    out["pred_home_rate"] = rate
    return out, rate


def add_elo_pred(df):
    out = df.copy()
    out["pred_elo"] = out["elo_home_win_prob"]
    return out


def fit_logistic_baseline(train_df):
    x_cols = ["margin", "seconds_remaining_game"]
    model = LogisticRegression(max_iter=200)
    model.fit(train_df[x_cols], train_df["home_win"])
    return model, x_cols


def fit_calibrator(raw_probs, y):
    iso = IsotonicRegression(out_of_bounds="clip")
    platt = LogisticRegression(max_iter=200)

    iso.fit(raw_probs, y)
    platt.fit(raw_probs.reshape(-1, 1), y)

    p_iso = iso.predict(raw_probs)
    p_platt = platt.predict_proba(raw_probs.reshape(-1, 1))[:, 1]

    # pick whichever calibrator has lower brier on calibrate season
    if brier_score_loss(y, p_iso) <= brier_score_loss(y, p_platt):
        return {"method": "isotonic", "model": iso}

    return {"method": "sigmoid", "model": platt}


def plot_reliability(df, proba_col, out_path):
    rel = reliability_table(df, proba_col)
    plt.figure(figsize=(6, 4))
    plt.plot(rel["avg_pred"], rel["actual_rate"], marker="o", label="model")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
    plt.xlabel("Predicted home win prob")
    plt.ylabel("Actual home win rate")
    plt.title("Reliability curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_brier_by_bucket(bucket_df, model_name, out_path):
    if bucket_df is None or len(bucket_df) == 0:
        return
    plt.figure(figsize=(7, 4))
    plt.bar(bucket_df["time_bucket"], bucket_df["brier"])
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Brier score")
    plt.title(f"Brier by game time {model_name}")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def run_shap(model, sample_df, out_path):
    import shap

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample_df[FEATURES])
    shap.summary_plot(shap_values, sample_df[FEATURES], show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_shap_by_time(model, test_df, out_path):
    # shows which inputs matter most as the game goes on
    groups = {
        "Score and time": [
            "margin", "margin_scaled", "seconds_remaining_game", "period", "scoring_run_5min"
        ],
        "Team strength (Elo)": ["elo_diff_home"],
        "Rest": ["home_rest_days", "away_rest_days", "home_b2b", "away_b2b"],
    }
    df = add_time_bucket(test_df)
    labels = [label for _, _, label in TIME_BUCKETS][::-1]

    rows = []
    for label in labels:
        part = df[df["time_bucket"] == label]
        part = part.sample(n=min(3000, len(part)), random_state=42)
        # lightgbm can return shap values itself and the last column is the base value
        shap_values = model.predict(part[FEATURES], pred_contrib=True)[:, :-1]
        shap_df = pd.DataFrame(shap_values, columns=FEATURES)
        size = {name: shap_df[cols].sum(axis=1).abs().mean() for name, cols in groups.items()}
        total = sum(size.values())
        rows.append({name: 100 * value / total for name, value in size.items()})

    share = pd.DataFrame(rows, index=labels)
    share.plot(marker="o", figsize=(8, 4))
    plt.ylabel("Share of SHAP impact (%)")
    plt.title("What drives the prediction as the game goes on")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    return share


def main():
    data_dir = "data"
    out_dir = Path(data_dir) / "models"
    plot_dir = Path(data_dir) / "results" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_experiment("nba_win_probability")
    df, games = build_modeling_table(data_dir=data_dir)

    # split by full season not random rows same game stays in one split
    train_mask = season_mask(df, TRAIN_SEASONS)
    cal_mask = season_mask(df, CALIBRATE_SEASONS)
    test_mask = season_mask(df, TEST_SEASONS)

    train_df = df[train_mask].copy()
    cal_df = df[cal_mask].copy()
    test_df = df[test_mask].copy()

    train_games = games[season_mask(games, TRAIN_SEASONS)]

    with mlflow.start_run(run_name="win_prob_pipeline"):
        # dumb baseline home win rate from train only
        test_df, home_rate = add_home_rate_pred(train_games, test_df)

        # pre game elo baseline
        test_df = add_elo_pred(test_df)

        # classic margin and clock logistic
        logit_model, x_cols = fit_logistic_baseline(train_df)
        test_df["pred_logistic"] = predict_logistic(logit_model, x_cols, test_df)

        # main lightgbm model
        lgbm = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
        timings = {}
        start = time.perf_counter()
        lgbm.fit(train_df[FEATURES], train_df["home_win"])
        timings["lgbm_fit"] = time.perf_counter() - start

        # fit calibration on 2024-25 never on test season
        start = time.perf_counter()
        cal_df = cal_df.copy()
        cal_df["pred_lgbm_raw"] = lgbm.predict_proba(cal_df[FEATURES])[:, 1]
        calibrator = fit_calibrator(
            cal_df["pred_lgbm_raw"].to_numpy(),
            cal_df["home_win"].astype(int).to_numpy(),
        )
        cal_method = calibrator["method"]
        timings["calibration"] = time.perf_counter() - start

        start = time.perf_counter()
        test_df["pred_lgbm_raw"] = lgbm.predict_proba(test_df[FEATURES])[:, 1]
        test_df["pred_lgbm"] = apply_calibrator(
            calibrator, test_df["pred_lgbm_raw"].to_numpy()
        )
        timings["test_predict"] = time.perf_counter() - start

        start = time.perf_counter()
        results = {}
        for name, col in [
            ("home_rate", "pred_home_rate"),
            ("elo", "pred_elo"),
            ("logistic", "pred_logistic"),
            ("lgbm_calibrated", "pred_lgbm"),
        ]:
            results[name] = metrics_for_frame(test_df, col)
            results[name].update(
                game_cluster_bootstrap_ci(test_df, col, n_boot=200)
            )

        # below zero means lgbm is better than logistic
        results["lgbm_minus_logistic"] = brier_diff_ci(
            test_df, "pred_lgbm", "pred_logistic"
        )
        timings["metrics_and_bootstrap"] = time.perf_counter() - start

        summary_path = Path(data_dir) / "results" / "test_metrics.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        # test predictions for the sql files and notebook
        pred_cols = [
            "game_id",
            "actionId",
            "season",
            "seconds_remaining_game",
            "home_win",
            "pred_elo",
            "pred_logistic",
            "pred_lgbm",
        ]
        test_df[pred_cols].to_parquet(
            Path(data_dir) / "processed" / "test_predictions.parquet", index=False
        )

        joblib.dump(lgbm, out_dir / "lgbm_model.joblib")
        joblib.dump(logit_model, out_dir / "logistic_model.joblib")
        joblib.dump(calibrator, out_dir / "calibrator.joblib")
        joblib.dump(
            {"features": FEATURES, "home_rate": home_rate, "calibration": cal_method},
            out_dir / "metadata.joblib",
        )

        start = time.perf_counter()
        bucket = metrics_by_time_bucket(test_df, "pred_lgbm")
        bucket_logistic = metrics_by_time_bucket(test_df, "pred_logistic")
        both = pd.concat(
            [bucket.assign(model="lgbm"), bucket_logistic.assign(model="logistic")]
        )
        both.to_csv(Path(data_dir) / "results" / "brier_by_time_bucket.csv", index=False)

        plot_reliability(test_df, "pred_lgbm", plot_dir / "reliability_lgbm.png")
        plot_brier_by_bucket(bucket, "LGBM calibrated", plot_dir / "brier_by_bucket_lgbm.png")

        shap_sample = test_df[FEATURES].sample(
            n=min(3000, len(test_df)), random_state=42
        )
        run_shap(lgbm, shap_sample, plot_dir / "shap_summary.png")
        share = plot_shap_by_time(lgbm, test_df, plot_dir / "shap_by_time.png")
        share.round(1).to_csv(Path(data_dir) / "results" / "shap_by_time.csv")
        timings["buckets_plots_shap"] = time.perf_counter() - start

        timing_path = Path(data_dir) / "results" / "train_timings.json"
        timing_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
        print("Seconds per step:", json.dumps(timings, indent=2))

        mlflow.log_param("train_seasons", ",".join(TRAIN_SEASONS))
        mlflow.log_param("calibration_season", ",".join(CALIBRATE_SEASONS))
        mlflow.log_param("test_season", ",".join(TEST_SEASONS))
        mlflow.log_param("calibration_method", cal_method)

        for model_name, metric_dict in results.items():
            for metric_name, value in metric_dict.items():
                mlflow.log_metric(f"{model_name}_{metric_name}", value)

        mlflow.log_artifact(str(summary_path))
        mlflow.log_artifact(str(plot_dir / "reliability_lgbm.png"))
        mlflow.log_artifact(str(plot_dir / "brier_by_bucket_lgbm.png"))
        mlflow.log_artifact(str(plot_dir / "shap_summary.png"))
        mlflow.log_artifact(str(plot_dir / "shap_by_time.png"))

        print("Test metrics:", json.dumps(results, indent=2))
        print(f"Saved models to {out_dir}")


if __name__ == "__main__":
    main()