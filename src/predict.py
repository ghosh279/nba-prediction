# small prediction helpers shared by training and the app
FEATURES = [
    "seconds_remaining_game",
    "margin",
    "margin_scaled",
    "period",
    "scoring_run_5min",
    "elo_diff_home",
    "home_rest_days",
    "away_rest_days",
    "home_b2b",
    "away_b2b",
]


def predict_logistic(model, x_cols, df):
    return model.predict_proba(df[x_cols])[:, 1]


def apply_calibrator(calibrator, raw_probs):
    method = calibrator["method"]
    model = calibrator["model"]

    if method == "isotonic":
        return model.predict(raw_probs)

    return model.predict_proba(raw_probs.reshape(-1, 1))[:, 1]
