import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

MIN_GAMES = 5

# one model per stat
# target = actual column name, baseline = last 5 game average feature
STAT_CONFIG = {
    "pts": {"target": "PTS", "baseline": "last_5_pts", "label": "Points"},
    "reb": {"target": "REB", "baseline": "last_5_reb", "label": "Rebounds"},
    "ast": {"target": "AST", "baseline": "last_5_ast", "label": "Assists"},
    "blk": {"target": "BLK", "baseline": "last_5_blk", "label": "Blocks"},
    "stl": {"target": "STL", "baseline": "last_5_stl", "label": "Steals"},
    "fg": {"target": "FG_PCT", "baseline": "last_5_fg", "label": "Field Goal %"},
}


def engineer_features(df):
    # add features from past games only
    df = df.copy()
    df = df.sort_values("GAME_DATE", ascending=True).reset_index(drop=True)

    df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce").fillna(0)

    # shift(1) means do not include the current game in the average
    df["last_5_pts"] = df["PTS"].shift(1).rolling(window=5, min_periods=1).mean()
    df["last_10_pts"] = df["PTS"].shift(1).rolling(window=10, min_periods=1).mean()

    df["last_5_reb"] = df["REB"].shift(1).rolling(window=5, min_periods=1).mean()
    df["last_10_reb"] = df["REB"].shift(1).rolling(window=10, min_periods=1).mean()

    df["last_5_ast"] = df["AST"].shift(1).rolling(window=5, min_periods=1).mean()
    df["last_10_ast"] = df["AST"].shift(1).rolling(window=10, min_periods=1).mean()

    df["last_5_blk"] = df["BLK"].shift(1).rolling(window=5, min_periods=1).mean()
    df["last_10_blk"] = df["BLK"].shift(1).rolling(window=10, min_periods=1).mean()

    df["last_5_stl"] = df["STL"].shift(1).rolling(window=5, min_periods=1).mean()
    df["last_10_stl"] = df["STL"].shift(1).rolling(window=10, min_periods=1).mean()

    df["last_5_fg"] = df["FG_PCT"].shift(1).rolling(window=5, min_periods=1).mean()
    df["last_10_fg"] = df["FG_PCT"].shift(1).rolling(window=10, min_periods=1).mean()

    # home games have "vs." in the matchup column
    df["is_home"] = df["MATCHUP"].apply(lambda x: 1 if "vs." in x else 0)

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["rest_days"] = df["GAME_DATE"].diff().dt.days.fillna(1)

    df["avg_min"] = df["MIN"].shift(1).rolling(window=5, min_periods=1).mean().fillna(0)

    return df


def train_single_model(df, features, target_col, baseline_col):
    # train one gradient boosting model for one stat
    data = df.dropna(subset=[target_col]).copy()

    # fill missing feature values with the median
    for col in features + [baseline_col]:
        data[col] = data[col].fillna(data[col].median())

    X = data[features]
    y = data[target_col]
    baseline = data[baseline_col]

    model = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42,
    )

    # if there are very few games, just train on all of them
    if len(data) < MIN_GAMES:
        model.fit(X, y)
        model_preds = model.predict(X)
        model_mae = mean_absolute_error(y, model_preds)
        baseline_mae = mean_absolute_error(y, baseline)
        return model, model_mae, baseline_mae

    # time-based split: first 80% train, last 20% test
    split_index = int(len(data) * 0.8)
    split_index = max(1, min(split_index, len(data) - 1))

    X_train = X.iloc[:split_index]
    y_train = y.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_test = y.iloc[split_index:]
    baseline_test = baseline.iloc[split_index:]

    model.fit(X_train, y_train)

    model_preds = model.predict(X_test)
    model_mae = mean_absolute_error(y_test, model_preds)

    # baseline guess = last 5 game average
    baseline_mae = mean_absolute_error(y_test, baseline_test)

    return model, model_mae, baseline_mae


def train_model(df):
    # train all 6 models and return them in a dictionary
    df = engineer_features(df)

    game_features = ["is_home", "rest_days", "avg_min"]
    models = {}

    for stat_key, stat_info in STAT_CONFIG.items():
        features = [
            f"last_5_{stat_key}",
            f"last_10_{stat_key}",
        ] + game_features

        model, model_mae, baseline_mae = train_single_model(
            df,
            features,
            stat_info["target"],
            stat_info["baseline"],
        )

        models[stat_key] = {
            "model": model,
            "model_mae": model_mae,
            "baseline_mae": baseline_mae,
            "features": features,
            "label": stat_info["label"],
        }

    return models, df


def get_metrics_table(models):
    # make a table for the streamlit app
    rows = []

    for stat_key in STAT_CONFIG:
        stat_info = models[stat_key]
        improvement = stat_info["baseline_mae"] - stat_info["model_mae"]

        rows.append(
            {
                "Stat": stat_info["label"],
                "Model MAE": round(stat_info["model_mae"], 2),
                "Baseline MAE": round(stat_info["baseline_mae"], 2),
                "Improvement": round(improvement, 2),
            }
        )

    return pd.DataFrame(rows)


def predict_next_game(models, df, is_home, rest_days, minutes):
    # use the most recent game row plus user inputs for the next game
    df = engineer_features(df)
    last_game = df.iloc[-1]

    # these come from the app sliders
    next_game_inputs = {
        "is_home": is_home,
        "rest_days": rest_days,
        "avg_min": minutes,
    }

    results = {}

    for stat_key, stat_info in STAT_CONFIG.items():
        model = models[stat_key]["model"]
        features = models[stat_key]["features"]

        # build one row of input data for the model
        input_row = {}
        for feature in features:
            if feature in next_game_inputs:
                input_row[feature] = next_game_inputs[feature]
            else:
                input_row[feature] = last_game[feature]

        pred = model.predict(pd.DataFrame([input_row]))[0]

        # blocks and steals cannot be negative
        if stat_key in ["blk", "stl"]:
            pred = max(0, pred)

        if stat_key == "fg":
            pred = round(float(pred), 3)
        else:
            pred = round(float(pred), 1)

        results[stat_info["label"]] = pred

    return results
