import pandas as pd


def add_rest_features(games_df):
    games = games_df.sort_values(["game_date", "game_id"]).copy()
    games["game_date"] = pd.to_datetime(games["game_date"])

    home_rows = games[
        ["game_id", "game_date", "home_team_id", "away_team_id", "season"]
    ].copy()
    home_rows["team_id"] = home_rows["home_team_id"]
    home_rows["is_home"] = 1

    away_rows = games[
        ["game_id", "game_date", "home_team_id", "away_team_id", "season"]
    ].copy()
    away_rows["team_id"] = away_rows["away_team_id"]
    away_rows["is_home"] = 0

    long_df = pd.concat([home_rows, away_rows], ignore_index=True)
    long_df = long_df.sort_values(["team_id", "game_date", "game_id"])

    # shift so rest days ignore this game
    long_df["prev_game_date"] = long_df.groupby("team_id")["game_date"].shift(1)
    long_df["rest_days"] = (long_df["game_date"] - long_df["prev_game_date"]).dt.days
    long_df["rest_days"] = long_df["rest_days"].fillna(3).clip(0, 7)
    long_df["is_b2b"] = (long_df["rest_days"] <= 1).astype(int)

    home_rest = long_df[long_df["is_home"] == 1][["game_id", "rest_days", "is_b2b"]]
    home_rest = home_rest.rename(
        columns={"rest_days": "home_rest_days", "is_b2b": "home_b2b"}
    )

    away_rest = long_df[long_df["is_home"] == 0][["game_id", "rest_days", "is_b2b"]]
    away_rest = away_rest.rename(
        columns={"rest_days": "away_rest_days", "is_b2b": "away_b2b"}
    )

    out = games.merge(home_rest, on="game_id", how="left")
    out = out.merge(away_rest, on="game_id", how="left")
    return out