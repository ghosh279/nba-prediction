# train the models and test them on the 2025-26 season
# python -m src.model
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    CALIBRATE_SEASONS,
    LGBM_FEATURES,
    PREGAME_FEATURES,
    TEST_SEASONS,
    TRAIN_SEASONS,
    WIN_FEATURES,
    add_pregame,
)

DATA = Path("data")

TIME_BUCKETS = [
    (0, 120, "0-2 min left"),
    (120, 360, "2-6 min left"),
    (360, 720, "6-12 min left"),
    (720, 1440, "12-24 min left"),
    (1440, 2881, "24-48 min left"),
]


# ---- scoring ----


def score(df, col):
    p = df[col].clip(1e-6, 1 - 1e-6)
    return {
        "brier": float(brier_score_loss(df["home_win"], p)),
        "log_loss": float(log_loss(df["home_win"], p)),
    }


def score_by_time(df, col):
    rows = {}
    for low, high, label in TIME_BUCKETS:
        rows[label] = score(df[df["seconds_remaining_game"].between(low, high, "left")], col)
    return pd.DataFrame(rows).T


def reliability_table(df, col, n_bins=10):
    bins = pd.qcut(df[col], q=n_bins, duplicates="drop")
    return df.groupby(bins, observed=True).agg(
        avg_pred=(col, "mean"), actual_rate=("home_win", "mean"), plays=(col, "size")
    )


def bootstrap_brier(df, col, n_boot=2000):
    # plays in one game are related so resample whole games
    # adding up the error once per game keeps this fast
    error = (df[col] - df["home_win"]) ** 2
    per_game = error.groupby(df["game_id"]).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(42)
    scores = []
    for _ in range(n_boot):
        pick = per_game[rng.integers(0, len(per_game), len(per_game))]
        scores.append(pick[:, 0].sum() / pick[:, 1].sum())
    return np.array(scores)


def ci(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


# ---- models ----


def fit_logistic(df, cols):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    return model.fit(df[cols], df["home_win"])


def fit_lgbm(df):
    # a bigger lead or better team can only raise the home chance
    up = ["margin", "margin_scaled", "pregame"]
    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=2000,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        random_state=42,
        monotone_constraints=[1 if c in up else 0 for c in LGBM_FEATURES],
        verbose=-1,
    )
    return model.fit(df[LGBM_FEATURES], df["home_win"])


# ---- charts ----


def plot_reliability(df, path):
    rel = reliability_table(df, "pred_main")
    plt.figure(figsize=(6, 4))
    plt.plot(rel["avg_pred"], rel["actual_rate"], marker="o", label="Main model")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
    plt.xlabel("Predicted home win probability")
    plt.ylabel("Actual home win rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_shap_by_time(model, df, path):
    # shows which inputs matter most as the game goes on
    groups = {
        "Score and time": [
            "margin", "margin_scaled", "seconds_remaining_game", "period", "scoring_run_5min"
        ],
        "Pre-game forecast": ["pregame"],
        "Team fouls": ["home_team_fouls", "away_team_fouls"],
    }
    rows = {}
    for low, high, label in TIME_BUCKETS[::-1]:
        part = df[df["seconds_remaining_game"].between(low, high, "left")]
        part = part.sample(n=min(3000, len(part)), random_state=42)
        # lightgbm returns shap values itself and the last column is the base value
        values = model.predict(part[LGBM_FEATURES], pred_contrib=True)[:, :-1]
        values = pd.DataFrame(values, columns=LGBM_FEATURES)
        size = {name: values[cols].sum(axis=1).abs().mean() for name, cols in groups.items()}
        rows[label] = {name: 100 * v / sum(size.values()) for name, v in size.items()}

    share = pd.DataFrame(rows).T
    share.plot(marker="o", figsize=(8, 4))
    plt.ylabel("Share of SHAP impact (%)")
    plt.title("What drives the prediction as the game goes on")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return share


def save_replay_games(test):
    # random test games so the app stays small
    ids = test["game_id"].drop_duplicates().sample(n=40, random_state=42)
    dates = pd.read_parquet(DATA / "processed" / "games" / "season=2025-26" / "games.parquet")
    replay = test[test["game_id"].isin(ids)].merge(dates[["game_id", "game_date"]], on="game_id")
    cols = [
        "game_id", "game_date", "actionId", "period", "clock_seconds", "game_elapsed",
        "seconds_remaining_game", "home_team", "away_team", "home_score", "away_score",
        "margin", "margin_scaled", "home_team_fouls", "away_team_fouls", "home_win",
        "description",
    ]
    replay[cols + PREGAME_FEATURES].to_parquet(DATA / "deploy" / "replay.parquet", index=False)


def main():
    df = pd.read_parquet(DATA / "processed" / "modeling_table.parquet")

    # split by season so one game is never in two groups
    train = df[df["season"].isin(TRAIN_SEASONS)]
    cal = df[df["season"].isin(CALIBRATE_SEASONS)]
    test = df[df["season"].isin(TEST_SEASONS)]
    save_replay_games(test)

    # pre game model has one row per game
    pregame_model = fit_logistic(train.drop_duplicates("game_id").fillna({"net_rating_diff": 0}), PREGAME_FEATURES)
    train, cal, test = [add_pregame(part, pregame_model) for part in (train, cal, test)]

    # simple model, main model and lightgbm
    simple_cols = ["margin", "seconds_remaining_game"]
    simple_model = fit_logistic(train, simple_cols)
    win_model = fit_logistic(train, WIN_FEATURES)
    lgbm = fit_lgbm(train)

    # calibrate lightgbm on 2024-25 and never on the test season
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(lgbm.predict_proba(cal[LGBM_FEATURES])[:, 1], cal["home_win"])

    test["pred_home_rate"] = train.drop_duplicates("game_id")["home_win"].mean()
    test["pred_elo"] = test["elo_home_win_prob"]
    test["pred_pregame"] = 1 / (1 + np.exp(-test["pregame"]))
    test["pred_simple"] = simple_model.predict_proba(test[simple_cols])[:, 1]
    test["pred_lgbm"] = calibrator.predict(lgbm.predict_proba(test[LGBM_FEATURES])[:, 1])
    test["pred_main"] = win_model.predict_proba(test[WIN_FEATURES])[:, 1]

    names = ["home_rate", "elo", "pregame", "simple", "lgbm", "main"]
    boot = {name: bootstrap_brier(test, f"pred_{name}") for name in names}
    results = {"models": {}, "differences": {}, "brier_by_time": {}}
    for name in names:
        results["models"][name] = {**score(test, f"pred_{name}"), "brier_ci": ci(boot[name])}
        results["brier_by_time"][name] = score_by_time(test, f"pred_{name}")["brier"].to_dict()

    # below zero means the first model is better
    for a, b in [("pregame", "elo"), ("main", "simple"), ("main", "lgbm")]:
        diff = boot[a] - boot[b]
        results["differences"][f"{a}_minus_{b}"] = {"brier": float(diff.mean()), "ci": ci(diff)}

    out = DATA / "results"
    plot_reliability(test, out / "reliability.png")
    share = plot_shap_by_time(lgbm, test, out / "shap_by_time.png")
    results["shap_share_by_time"] = share.round(1).T.to_dict()
    (out / "test_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # test predictions for the sql queries and notebook
    cols = ["game_id", "actionId", "seconds_remaining_game", "home_win"]
    test[cols + [f"pred_{n}" for n in names]].to_parquet(
        DATA / "processed" / "test_predictions.parquet", index=False
    )

    # only the two models the app uses
    joblib.dump({"pregame": pregame_model, "win": win_model}, DATA / "deploy" / "models.joblib")

    mlflow.set_experiment("nba_win_probability")
    with mlflow.start_run():
        mlflow.log_params({"train": TRAIN_SEASONS, "calibrate": CALIBRATE_SEASONS, "test": TEST_SEASONS})
        for name in names:
            mlflow.log_metric(f"{name}_brier", results["models"][name]["brier"])
            mlflow.log_metric(f"{name}_log_loss", results["models"][name]["log_loss"])
        mlflow.log_artifacts(str(out))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
