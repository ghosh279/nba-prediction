# NBA Win Probability

**Try the app: [nba-win-prob.streamlit.app](https://nba-win-prob.streamlit.app/)**

This project estimates the chance that the home team wins an NBA game, before it starts and after every play. It uses the score, the time left, team strength, recent form, missing players, rest and team fouls.

It is a learning project. It is not a betting tool, it is not affiliated with the NBA, and it will not match ESPN's win probability model.

## The app

- **Live game:** follow one of today's games. It shows the pre-game forecast until tip-off, then updates every 20 seconds and saves each prediction so it can be checked later.
- **Standings:** current standings with each team's Elo rating and recent form. They update by themselves.
- **2025-2026 season games:** pick any regular season game from last season and see how each team's chance of winning changed after every play.

The model was trained on NBA data. The app gets this season's scores, box scores, standings and injuries from ESPN because the NBA site times out on cloud servers. I checked that both sources give the same Elo and net ratings.

## Results

Tested on the 2025-26 regular season (1,225 games), which was not used for training or calibration. Brier score is the average squared error of a probability, so lower is better.

| Model | Brier | 95% CI | Log loss |
|---|---|---|---|
| Home win rate only | 0.247 | 0.244 to 0.251 | 0.687 |
| Elo (before the game) | 0.211 | 0.202 to 0.221 | 0.610 |
| Pre-game model | 0.204 | 0.195 to 0.213 | 0.594 |
| Logistic with only margin and time | 0.166 | 0.159 to 0.174 | 0.494 |
| LightGBM (calibrated) | 0.145 | 0.138 to 0.153 | 0.436 |
| **Main model (logistic)** | **0.145** | 0.137 to 0.153 | 0.434 |

- The pre-game model beats Elo by 0.006 (95% CI 0.002 to 0.010).
- The main model beats the margin and time model by 0.022 (95% CI 0.017 to 0.026).
- The main model and LightGBM are too close to separate (95% CI -0.002 to 0.000), so the app uses the simpler one.

The confidence intervals resample whole games, because plays from the same game are related.

### By time left

| Time left | Main model | LightGBM | Margin and time |
|---|---|---|---|
| 0-2 min | 0.048 | 0.049 | 0.088 |
| 2-6 min | 0.074 | 0.075 | 0.085 |
| 6-12 min | 0.100 | 0.101 | 0.107 |
| 12-24 min | 0.134 | 0.134 | 0.144 |
| 24-48 min | 0.183 | 0.184 | 0.213 |

![Reliability curve](data/results/reliability.png)

## Data

- Play-by-play for 4,910 regular season games from 2022-23 to 2025-26, about 2.4 million rows
- Team and player box scores for the same seasons
- Collected with [nba_api](https://github.com/swar/nba_api) and saved as Parquet

| Season | Used for |
|---|---|
| 2021-22 | Elo warm-up (no play-by-play) |
| 2022-23, 2023-24 | Training |
| 2024-25 | Calibration |
| 2025-26 | Testing |
| 2026-27 | Current ratings and live games only |

## S3 and Databricks

The project files were copied to an S3 bucket under `raw/`, `processed/` and `results/`.

Databricks Free Edition cannot read a private S3 bucket, so the same files were uploaded into Databricks. The notebook `nba_on_databricks.py` builds bronze, silver and gold tables, runs the SQL checks, then retrains the models and saves the run in MLflow.

The SQL checks found no missing margins, no missing clocks, no duplicate plays and no bad clocks. On the 2025-26 test season the retrained main model scored Brier 0.145 and log loss 0.434, the same as the local test result.

## Method

1. Download and clean the data.
2. Build the pre-game inputs using only earlier games: Elo, net rating over the last 10 games, rest days, and the usual fantasy points of regular players who are out.
3. Train a pre-game logistic model on those inputs.
4. Put its forecast into the in-game model with the margin, time left and team fouls. The forecast counts less as time runs out.
5. Train LightGBM on the same information to compare, and calibrate it on 2024-25.
6. Test on every game from 2025-26.

I chose the inputs and model settings using 2023-24 and 2024-25, not the test season. An earlier version of this project was also tested on 2025-26 and scored 0.162.

### What drives the prediction

These are SHAP values from the LightGBM model. Early in the game, the pre-game forecast matters almost as much as the score. By the last two minutes, the score and time left make up 92% of the prediction. Team fouls stay under 3%.

![SHAP by time left](data/results/shap_by_time.png)

## Bugs I fixed

- **Later scores leaking into earlier plays.** Some plays are numbered out of order in the NBA data, so filling in missing scores copied later scores backwards. This changed about 1% of rows. I fixed the order, added a data check and retrained.
- **LightGBM overfitting early in games.** It memorized team ratings and rest days from the training games and did worse than Elo before tip-off. Giving it one pre-game forecast and simpler trees fixed most of it.
- **Slow training run.** A 6 hour run was almost all bootstrap, not model training. Adding up the error once per game cut it to about a minute.

## Files

| File | What is in it |
|---|---|
| `app/app.py` | Streamlit app |
| `src/data.py` | Downloads, tables, live games and app files |
| `src/features.py` | Every model input |
| `src/model.py` | Training, testing and charts |
| `queries.sql` | 11 SQL queries that run with DuckDB |
| `nba_on_databricks.py` | Databricks notebook for the tables, SQL checks and retrain |
| `analysis.ipynb` | Analysis with tables and charts |

## How to run

```bash
pip install -r requirements.txt

# the app works right away with the small files in the repo
python -m streamlit run app/app.py

# download the data and train, the download is slow
python -m src.data
python -m src.model

# save the starting point the app builds on, only needed once a season
python -m src.data start

# check saved live predictions against the real results
python -m src.data score

# run the sql queries
python -m src.data sql

# copy the data to s3, the keys and bucket name come from .env
python -m src.data upload
```

## Limitations

- The missing player input uses who really played, which is only known close to tip-off. Healthy players who were rested or benched count as missing too.
- A player who has been out for more than 10 team games stops counting as missing, because the team's recent results already show it.
- It does not know who is on the court, foul trouble or injuries during the game.
- In overtime, time left only counts the current overtime period.
- Elo and recent form update once a day, so they do not include games being played right now.
- Testing used one season, so results could differ in other years.
- It only uses regular season games, not playoffs.
- It will not beat professional models.
- The NBA and ESPN data comes from unofficial endpoints that can change or stop working.
