# Databricks notebook source
# MAGIC %md
# MAGIC # NBA win probability
# MAGIC
# MAGIC This notebook loads the project files from a volume, builds bronze, silver and gold tables, runs the SQL checks, then retrains the models and saves the run in MLflow.
# MAGIC
# MAGIC Free Edition cannot read the private S3 bucket, so the same files were uploaded here.

# COMMAND ----------

# unzip the uploaded files into real folders
# extractall put backslashes in the names, so each file is written by hand
import shutil
import zipfile
from pathlib import Path

volume = Path("/Volumes/workspace/default/nba_files")
zip_path = volume / "nba_files.zip"

# remove the bad unzip from the first try, keep the zip
for item in volume.iterdir():
    if item.name == "nba_files.zip":
        continue
    if item.is_dir():
        shutil.rmtree(item)
    else:
        item.unlink()

with zipfile.ZipFile(zip_path) as z:
    for info in z.infolist():
        name = info.filename.replace("\\", "/")
        dest = volume / name
        if name.endswith("/"):
            dest.mkdir(parents=True, exist_ok=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(info.filename))

check = volume / "raw" / "pbp" / "plays_2022-23.parquet"
print("plays file exists", check.exists(), check)
print("unzipped", len(list(volume.rglob("*.parquet"))), "parquet files")

# COMMAND ----------

# bronze is the raw files, one table per source
from pyspark.sql import functions as F

seasons = ["2022-23", "2023-24", "2024-25", "2025-26"]
plays = None
for season in seasons:
    part = spark.read.parquet(str(volume / "raw" / "pbp" / f"plays_{season}.parquet"))
    part = part.withColumn("season", F.lit(season))
    plays = part if plays is None else plays.unionByName(part, allowMissingColumns=True)
plays.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("workspace.default.bronze_plays")

team_files = [str(p) for p in sorted((volume / "raw" / "box_scores").glob("T_*.parquet"))]
player_files = [str(p) for p in sorted((volume / "raw" / "box_scores").glob("P_*.parquet"))]
spark.read.parquet(*team_files).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
    "workspace.default.bronze_team_box"
)
spark.read.parquet(*player_files).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
    "workspace.default.bronze_player_box"
)

print("bronze_plays", spark.table("workspace.default.bronze_plays").count())
print("bronze_team_box", spark.table("workspace.default.bronze_team_box").count())
print("bronze_player_box", spark.table("workspace.default.bronze_player_box").count())

# COMMAND ----------

# silver is the cleaned plays and the game list
event_files = [str(volume / "processed" / "pbp" / f"season={s}" / "events.parquet") for s in seasons]
game_seasons = ["2021-22"] + seasons
game_files = [str(volume / "processed" / "games" / f"season={s}" / "games.parquet") for s in game_seasons]

spark.read.parquet(*event_files).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
    "workspace.default.silver_events"
)
spark.read.parquet(*game_files).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
    "workspace.default.silver_games"
)
print("silver_events", spark.table("workspace.default.silver_events").count())
print("silver_games", spark.table("workspace.default.silver_games").count())

# COMMAND ----------

# gold is the modeling table and the test predictions
# the sql checks use the modeling table as events, same as the local duckdb queries
spark.read.parquet(str(volume / "processed" / "modeling_table.parquet")).write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable("workspace.default.gold_events")
spark.read.parquet(str(volume / "processed" / "test_predictions.parquet")).write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable("workspace.default.gold_predictions")
spark.table("workspace.default.silver_games").write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
    "workspace.default.gold_games"
)
print("gold_events", spark.table("workspace.default.gold_events").count())
print("gold_predictions", spark.table("workspace.default.gold_predictions").count())
print("gold_games", spark.table("workspace.default.gold_games").count())

# COMMAND ----------

# MAGIC %sql
# MAGIC -- average home margin by time left
# MAGIC SELECT
# MAGIC   CASE
# MAGIC     WHEN seconds_remaining_game < 120 THEN '0-2 min'
# MAGIC     WHEN seconds_remaining_game < 360 THEN '2-6 min'
# MAGIC     WHEN seconds_remaining_game < 720 THEN '6-12 min'
# MAGIC     WHEN seconds_remaining_game < 1440 THEN '12-24 min'
# MAGIC     ELSE '24-48 min'
# MAGIC   END AS time_bucket,
# MAGIC   AVG(margin) AS avg_home_margin,
# MAGIC   COUNT(*) AS rows
# MAGIC FROM workspace.default.gold_events
# MAGIC GROUP BY 1
# MAGIC ORDER BY MIN(seconds_remaining_game) DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- home margin change over the last 5 min of game time
# MAGIC WITH ranked AS (
# MAGIC   SELECT
# MAGIC     game_id,
# MAGIC     game_elapsed,
# MAGIC     margin,
# MAGIC     scoring_run_5min,
# MAGIC     ROW_NUMBER() OVER (
# MAGIC       PARTITION BY game_id, game_elapsed
# MAGIC       ORDER BY actionId DESC
# MAGIC     ) AS rn
# MAGIC   FROM workspace.default.gold_events
# MAGIC ),
# MAGIC last_play AS (
# MAGIC   SELECT game_id, game_elapsed, margin, scoring_run_5min
# MAGIC   FROM ranked
# MAGIC   WHERE rn = 1
# MAGIC )
# MAGIC SELECT
# MAGIC   game_id,
# MAGIC   game_elapsed,
# MAGIC   margin,
# MAGIC   COALESCE(
# MAGIC     margin - LAST_VALUE(margin) OVER (
# MAGIC       PARTITION BY game_id
# MAGIC       ORDER BY game_elapsed
# MAGIC       RANGE BETWEEN UNBOUNDED PRECEDING AND 300 PRECEDING
# MAGIC     ),
# MAGIC     0
# MAGIC   ) AS margin_change_5min,
# MAGIC   scoring_run_5min AS python_value
# MAGIC FROM last_play
# MAGIC ORDER BY game_id, game_elapsed
# MAGIC LIMIT 20

# COMMAND ----------

# MAGIC %sql
# MAGIC -- average point margin over the last 10 games before this one
# MAGIC WITH team_games AS (
# MAGIC   SELECT game_id, season, game_date, home_team AS team, home_pts - away_pts AS margin
# MAGIC   FROM workspace.default.gold_games
# MAGIC   UNION ALL
# MAGIC   SELECT game_id, season, game_date, away_team, away_pts - home_pts
# MAGIC   FROM workspace.default.gold_games
# MAGIC )
# MAGIC SELECT
# MAGIC   game_id,
# MAGIC   game_date,
# MAGIC   team,
# MAGIC   AVG(margin) OVER (
# MAGIC     PARTITION BY team, season
# MAGIC     ORDER BY game_date, game_id
# MAGIC     ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
# MAGIC   ) AS margin_last_10
# MAGIC FROM team_games
# MAGIC ORDER BY team, game_date
# MAGIC LIMIT 20

# COMMAND ----------

# MAGIC %sql
# MAGIC -- rest days and back to back flag for each team
# MAGIC WITH team_games AS (
# MAGIC   SELECT game_id, CAST(game_date AS DATE) AS game_date, home_team_id AS team_id, home_team AS team
# MAGIC   FROM workspace.default.gold_games
# MAGIC   UNION ALL
# MAGIC   SELECT game_id, CAST(game_date AS DATE), away_team_id, away_team
# MAGIC   FROM workspace.default.gold_games
# MAGIC ),
# MAGIC with_prev AS (
# MAGIC   SELECT
# MAGIC     *,
# MAGIC     LAG(game_date) OVER (PARTITION BY team_id ORDER BY game_date, game_id) AS prev_date
# MAGIC   FROM team_games
# MAGIC ),
# MAGIC rest AS (
# MAGIC   SELECT
# MAGIC     game_id,
# MAGIC     game_date,
# MAGIC     team,
# MAGIC     LEAST(COALESCE(DATEDIFF(game_date, prev_date), 3), 7) AS rest_days
# MAGIC   FROM with_prev
# MAGIC )
# MAGIC SELECT
# MAGIC   *,
# MAGIC   CASE WHEN rest_days <= 1 THEN 1 ELSE 0 END AS is_b2b
# MAGIC FROM rest
# MAGIC ORDER BY team, game_date
# MAGIC LIMIT 20

# COMMAND ----------

# MAGIC %sql
# MAGIC -- count missing values
# MAGIC SELECT
# MAGIC   COUNT(*) AS total_rows,
# MAGIC   SUM(CASE WHEN margin IS NULL THEN 1 ELSE 0 END) AS null_margin_rows,
# MAGIC   SUM(CASE WHEN clock_seconds IS NULL THEN 1 ELSE 0 END) AS null_clock_rows
# MAGIC FROM workspace.default.gold_events

# COMMAND ----------

# MAGIC %sql
# MAGIC -- find plays saved more than once
# MAGIC SELECT COUNT(*) AS duplicate_plays
# MAGIC FROM (
# MAGIC   SELECT game_id, actionId
# MAGIC   FROM workspace.default.gold_events
# MAGIC   GROUP BY game_id, actionId
# MAGIC   HAVING COUNT(*) > 1
# MAGIC )

# COMMAND ----------

# MAGIC %sql
# MAGIC -- find bad clock times or negative scores
# MAGIC SELECT COUNT(*) AS bad_rows
# MAGIC FROM workspace.default.gold_events
# MAGIC WHERE clock_seconds < 0
# MAGIC    OR home_score < 0
# MAGIC    OR away_score < 0
# MAGIC    OR (period <= 4 AND clock_seconds > 720)
# MAGIC    OR (period > 4 AND clock_seconds > 300)

# COMMAND ----------

# MAGIC %sql
# MAGIC -- predicted vs actual win rate by bin on the test season
# MAGIC WITH binned AS (
# MAGIC   SELECT
# MAGIC     pred_main,
# MAGIC     home_win,
# MAGIC     NTILE(10) OVER (ORDER BY pred_main) AS prob_bin
# MAGIC   FROM workspace.default.gold_predictions
# MAGIC )
# MAGIC SELECT
# MAGIC   prob_bin,
# MAGIC   AVG(pred_main) AS avg_pred,
# MAGIC   AVG(home_win) AS actual_win_rate,
# MAGIC   COUNT(*) AS n
# MAGIC FROM binned
# MAGIC GROUP BY prob_bin
# MAGIC ORDER BY prob_bin

# COMMAND ----------

# MAGIC %sql
# MAGIC -- home win rate each season, and overtime games
# MAGIC SELECT
# MAGIC   season,
# MAGIC   AVG(home_win) AS home_win_rate,
# MAGIC   COUNT(*) AS games
# MAGIC FROM workspace.default.gold_games
# MAGIC GROUP BY season
# MAGIC ORDER BY season

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   season,
# MAGIC   COUNT(DISTINCT game_id) AS ot_games
# MAGIC FROM workspace.default.silver_events
# MAGIC WHERE period > 4
# MAGIC GROUP BY season
# MAGIC ORDER BY season

# COMMAND ----------

# MAGIC %sql
# MAGIC -- games where the pre game elo prediction was most wrong
# MAGIC WITH pregame AS (
# MAGIC   SELECT DISTINCT game_id, pred_elo
# MAGIC   FROM workspace.default.gold_predictions
# MAGIC )
# MAGIC SELECT
# MAGIC   p.game_id,
# MAGIC   g.game_date,
# MAGIC   g.away_team,
# MAGIC   g.home_team,
# MAGIC   g.away_pts,
# MAGIC   g.home_pts,
# MAGIC   p.pred_elo,
# MAGIC   ABS(p.pred_elo - g.home_win) AS abs_error
# MAGIC FROM pregame p
# MAGIC JOIN workspace.default.gold_games g ON p.game_id = g.game_id
# MAGIC ORDER BY abs_error DESC
# MAGIC LIMIT 25

# COMMAND ----------

# MAGIC %pip install lightgbm

# COMMAND ----------

# retrain the same models and log the test scores
# pip restarts python so the volume path is set again
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAIN = ["2022-23", "2023-24"]
CALIBRATE = ["2024-25"]
TEST = ["2025-26"]
PREGAME = [
    "elo_diff_home",
    "missing_value_diff",
    "net_rating_diff",
    "rest_diff",
    "home_b2b",
    "away_b2b",
]
WIN = ["margin", "margin_scaled", "pregame", "pregame_scaled", "foul_diff", "foul_scaled"]
LGBM = [
    "seconds_remaining_game",
    "margin",
    "margin_scaled",
    "period",
    "scoring_run_5min",
    "home_team_fouls",
    "away_team_fouls",
    "pregame",
]

# pregame and foul columns are added later, they are not in the parquet
cols = [
    "season",
    "game_id",
    "home_win",
    "seconds_remaining_game",
    "elo_home_win_prob",
    "margin",
    "margin_scaled",
    "period",
    "scoring_run_5min",
    "home_team_fouls",
    "away_team_fouls",
] + PREGAME
volume = Path("/Volumes/workspace/default/nba_files")
df = pd.read_parquet(volume / "processed" / "modeling_table.parquet", columns=cols)
train = df[df["season"].isin(TRAIN)]
cal = df[df["season"].isin(CALIBRATE)]
test = df[df["season"].isin(TEST)]


def fit_logistic(part, use):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    return model.fit(part[use], part["home_win"])


def add_pregame(part, model):
    out = part.copy()
    out["pregame"] = model.decision_function(out[PREGAME].fillna(0))
    time_left = out["seconds_remaining_game"]
    out["pregame_scaled"] = out["pregame"] * np.sqrt(time_left / 2880)
    out["foul_diff"] = out["home_team_fouls"] - out["away_team_fouls"]
    out["foul_scaled"] = out["foul_diff"] / np.sqrt(time_left + 1)
    return out


def score(part, col):
    p = part[col].clip(1e-6, 1 - 1e-6)
    return {
        "brier": float(brier_score_loss(part["home_win"], p)),
        "log_loss": float(log_loss(part["home_win"], p)),
    }


pregame_model = fit_logistic(train.drop_duplicates("game_id").fillna({"net_rating_diff": 0}), PREGAME)
train, cal, test = [add_pregame(part, pregame_model) for part in (train, cal, test)]

simple_cols = ["margin", "seconds_remaining_game"]
simple_model = fit_logistic(train, simple_cols)
win_model = fit_logistic(train, WIN)

test = test.copy()
test["pred_home_rate"] = train.drop_duplicates("game_id")["home_win"].mean()
test["pred_elo"] = test["elo_home_win_prob"]
test["pred_pregame"] = 1 / (1 + np.exp(-test["pregame"]))
test["pred_simple"] = simple_model.predict_proba(test[simple_cols])[:, 1]
test["pred_main"] = win_model.predict_proba(test[WIN])[:, 1]

names = ["home_rate", "elo", "pregame", "simple", "main"]

# lightgbm is only a comparison, skip it if the library is missing
try:
    import lightgbm as lgb

    up = ["margin", "margin_scaled", "pregame"]
    lgbm = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=2000,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        random_state=42,
        monotone_constraints=[1 if c in up else 0 for c in LGBM],
        verbose=-1,
    )
    lgbm.fit(train[LGBM], train["home_win"])
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(lgbm.predict_proba(cal[LGBM])[:, 1], cal["home_win"])
    test["pred_lgbm"] = calibrator.predict(lgbm.predict_proba(test[LGBM])[:, 1])
    names.append("lgbm")
except ImportError:
    print("lightgbm not installed, skipped")

results = {}
for name in names:
    results[name] = score(test, f"pred_{name}")
    print(name, results[name])

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/nba_win_probability")
with mlflow.start_run(run_name="databricks_retrain"):
    mlflow.log_params({"train": ",".join(TRAIN), "calibrate": ",".join(CALIBRATE), "test": ",".join(TEST)})
    for name in names:
        mlflow.log_metric(f"{name}_brier", results[name]["brier"])
        mlflow.log_metric(f"{name}_log_loss", results[name]["log_loss"])
    mlflow.sklearn.log_model(win_model, "main_model")
print("logged to mlflow")
