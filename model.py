import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

MIN_GAMES = 5

STAT_CONFIG = {
    "pts": {"target": "PTS", "baseline": "last_5_pts", "label": "Points"},
    "reb": {"target": "REB", "baseline": "last_5_reb", "label": "Rebounds"},
    "ast": {"target": "AST", "baseline": "last_5_ast", "label": "Assists"},
    "blk": {"target": "BLK", "baseline": "last_5_blk", "label": "Blocks"},
    "stl": {"target": "STL", "baseline": "last_5_stl", "label": "Steals"},
    "fg": {"target": "FG_PCT", "baseline": "last_5_fg", "label": "Field Goal %"},
}


def engineer_features(df):
    df = df.copy()
    df = df.sort_values("GAME_DATE", ascending=True).reset_index(drop=True)

    df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce").fillna(0)

    # shift(1) so rolling stats only use past games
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

    df["is_home"] = df["MATCHUP"].apply(lambda x: 1 if "vs." in x else 0)

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["rest_days"] = df["GAME_DATE"].diff().dt.days.fillna(1)

    df["avg_min"] = df["MIN"].shift(1).rolling(window=5, min_periods=1).mean().fillna(0)

    return df


def train_single_model(df, features, target, baseline_col):
    data = df.dropna(subset=[target]).copy()

    for col in features + [baseline_col]:
        data[col] = data[col].fillna(data[col].median())

    X = data[features]
    y = data[target]
    baseline = data[baseline_col]

    model = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42,
    )

    if len(data) < MIN_GAMES:
        model.fit(X, y)
        model_preds = model.predict(X)
        model_mae = mean_absolute_error(y, model_preds)
        baseline_mae = mean_absolute_error(y, baseline)
        return model, model_mae, baseline_mae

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
    baseline_mae = mean_absolute_error(y_test, baseline_test)

    return model, model_mae, baseline_mae


def train_model(df):
    df = engineer_features(df)

    base_features = ["is_home", "rest_days", "avg_min"]
    models = {}

    for key, config in STAT_CONFIG.items():
        prefix = key if key != "fg" else "fg"
        features = [f"last_5_{prefix}", f"last_10_{prefix}"] + base_features

        model, model_mae, baseline_mae = train_single_model(
            df,
            features,
            config["target"],
            config["baseline"],
        )

        models[key] = {
            "model": model,
            "model_mae": model_mae,
            "baseline_mae": baseline_mae,
            "features": features,
            "label": config["label"],
        }

    return models, df


def get_metrics_table(models):
    rows = []

    for key in STAT_CONFIG:
        info = models[key]
        improvement = info["baseline_mae"] - info["model_mae"]
        rows.append(
            {
                "Stat": info["label"],
                "Model MAE": round(info["model_mae"], 3),
                "Baseline MAE": round(info["baseline_mae"], 3),
                "Improvement": round(improvement, 3),
            }
        )

    return pd.DataFrame(rows)


def predict_next_game(models, df, is_home, rest_days, minutes):
    df = engineer_features(df)
    last_row = df.iloc[-1]

    base = {
        "is_home": is_home,
        "rest_days": rest_days,
        "avg_min": minutes,
    }

    results = {}

    for key, config in STAT_CONFIG.items():
        info = models[key]
        model = info["model"]
        features = info["features"]

        input_row = {}
        for feature in features:
            if feature in base:
                input_row[feature] = base[feature]
            else:
                input_row[feature] = last_row[feature]

        pred = model.predict(pd.DataFrame([input_row]))[0]

        if key in ["blk", "stl"]:
            pred = max(0, pred)

        if key == "fg":
            pred = round(float(pred), 3)
        else:
            pred = round(float(pred), 1)

        results[config["label"]] = pred

    return results
