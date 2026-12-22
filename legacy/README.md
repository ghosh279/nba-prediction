# NBA Player Performance Predictor

Predict a player's next-game stats using historical game logs and Gradient Boosting models.

## What it predicts

- Points
- Rebounds
- Assists
- Blocks
- Steals
- Field Goal %

## How it works

1. Pull player game logs from the NBA API
2. Build features like last 5/10 game averages, home/away, rest days, and minutes
3. Train one Gradient Boosting model per stat
4. Compare model performance to a simple baseline (last 5-game average)
5. Show predictions in a Streamlit app

## Setup

```bash
pip install -r requirements.txt
```

## Run the app

```bash
python -m streamlit run app.py
```

## Evaluation

Each stat is evaluated with **MAE (Mean Absolute Error)** on the most recent 20% of games.

- **Model MAE**: average error from the Gradient Boosting model
- **Baseline MAE**: average error from predicting the last 5-game average
- **Improvement**: baseline MAE minus model MAE

If improvement is positive, the model beats the simple baseline.

## Example

For Stephen Curry in the 2024-25 season, the app may show:

| Stat | Model MAE | Baseline MAE | Improvement |
|---|---:|---:|---:|
| Points | 4.2 | 5.1 | 0.9 |

That means the model is about 0.9 points better on average than the baseline.

## Project structure

- `data.py` - download player game logs from the NBA API
- `model.py` - feature engineering, training, and prediction
- `app.py` - Streamlit web app

## Notes

- Predictions are estimates, not guarantees
- Some players may not have enough games in the selected season
- The app automatically falls back to the previous season when needed
