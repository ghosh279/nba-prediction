# NBA Win Probability

This project estimates the chance that the home team wins an NBA game, at any moment of the game. It uses the score, the time left, team strength and rest days.

It is a learning project. It is not a betting tool, it is not affiliated with the NBA, and it will not match ESPN's win probability model.

## The app

- **Replay past game:** pick a finished game and see how each team's chance of winning changed after every play.
- **Pre-game forecast:** pick two teams and see who is favored, using current Elo ratings.

## Results

Tested on the 2025-26 regular season (1,225 games), which was not used for training or calibration. Brier score is the average squared error of a probability, so lower is better.

| Model | Brier | 95% CI | Log loss |
|---|---|---|---|
| Home win rate only | 0.247 | 0.243 to 0.250 | 0.687 |
| Elo (before the game) | 0.211 | 0.202 to 0.220 | 0.610 |
| Logistic (margin and time left) | 0.166 | 0.159 to 0.173 | 0.494 |
| **LightGBM (calibrated)** | **0.162** | 0.154 to 0.170 | 0.482 |

LightGBM scored slightly better than logistic, but the difference is not statistically clear: -0.004, with a 95% CI from -0.011 to 0.002. The confidence intervals resample whole games, because plays from the same game are related.

### By time left

| Time left | LightGBM | Logistic |
|---|---|---|
| 0-2 min | **0.054** | 0.088 |
| 2-6 min | **0.083** | 0.085 |
| 6-12 min | 0.112 | **0.107** |
| 12-24 min | 0.150 | **0.144** |
| 24-48 min | **0.206** | 0.213 |

LightGBM helps most in the last two minutes. The simple logistic model is better in the middle of the game.

![Reliability curve](data/results/plots/reliability_lgbm.png)

## Data

- Play-by-play for 4,910 regular season games from 2022-23 to 2025-26, about 2.4 million rows
- Collected with [nba_api](https://github.com/swar/nba_api) and saved as Parquet

| Season | Used for |
|---|---|
| 2021-22 | Elo warm-up (final scores only) |
| 2022-23, 2023-24 | Training |
| 2024-25 | Calibration |
| 2025-26 | Testing |

## Method

1. Download and clean the play-by-play data.
2. Build Elo ratings and rest days using only earlier games.
3. Build in-game features: margin, time left, period and the 5 minute scoring run.
4. Train logistic regression and LightGBM on the training seasons.
5. Calibrate LightGBM on 2024-25.
6. Test on every game from 2025-26.

### What drives the prediction

Early in the game, team strength matters about as much as the score. By the last two minutes, the score and time left make up 87% of the prediction and team strength is down to 9%.

![SHAP by time left](data/results/plots/shap_by_time.png)

## Bugs I fixed

- **Later scores leaking into earlier plays.** Some plays are numbered out of order in the NBA data, so filling in missing scores copied later scores backwards. This changed about 1% of rows. I found it after the first test run, fixed the order, added a data check, and retrained with the same model settings. The Brier scores changed by less than 0.001.
- **Slow training run.** A 6 hour run was almost all bootstrap, not model training. Adding up the error once per game cut the full run to about 40 seconds with the same results.

## Project layout

| Folder | What is in it |
|---|---|
| `src/` | Data pipeline, features, training and evaluation |
| `sql/` | 10 queries that run on the Parquet files with DuckDB |
| `notebooks/` | Analysis with tables and charts |
| `app/` | Streamlit app with game replay and pre-game forecast |
| `scripts/` | Data checks and the training speed test |

## How to run

```bash
pip install -r requirements.txt

# the app works right away with the small files in the repo
python -m streamlit run app/app.py

# download the data and train, the download is slow
python -m src.build_all_seasons
python -m src.train_pipeline
python -m src.build_deploy_data

# add this season's results to the team ratings
python -m src.update_ratings

# run the sql queries
python -m src.run_sql
```

## Limitations

- LightGBM overfits early in games. Before tip-off it does worse than Elo, so the app uses Elo for the pre-game forecast.
- The model does not know about injuries, lineups, possession or trades.
- Predictions are not forced to 0% or 100% when the game ends.
- In overtime, time left only counts the current overtime period.
- The pre-game ratings only change when `src/update_ratings.py` is run again. The app shows the date they go up to.
- Calibration used one season and testing used one season, so results could differ in other years.
- It only uses regular season games, not playoffs.
- It will not beat professional models.
- `nba_api` uses unofficial NBA endpoints that can change or stop working.
