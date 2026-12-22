# every model input is built here using only what was known at that moment
from collections import defaultdict, deque

import numpy as np
import pandas as pd

# each season has one job so the test stays fair
WARMUP_SEASONS = ["2021-22"]
TRAIN_SEASONS = ["2022-23", "2023-24"]
CALIBRATE_SEASONS = ["2024-25"]
TEST_SEASONS = ["2025-26"]
CURRENT_SEASON = "2026-27"
PBP_SEASONS = TRAIN_SEASONS + CALIBRATE_SEASONS + TEST_SEASONS
ALL_SEASONS = WARMUP_SEASONS + PBP_SEASONS

START_ELO = 1500
K_FACTOR = 20
HOME_COURT_ELO = 68
SEASON_CARRY = 0.75

LAST_N_GAMES = 10
MIN_MINUTES = 15

# known before tip off
PREGAME_FEATURES = [
    "elo_diff_home",
    "missing_value_diff",
    "net_rating_diff",
    "rest_diff",
    "home_b2b",
    "away_b2b",
]

# main in game model
WIN_FEATURES = [
    "margin",
    "margin_scaled",
    "pregame",
    "pregame_scaled",
    "foul_diff",
    "foul_scaled",
]

# lightgbm
LGBM_FEATURES = [
    "seconds_remaining_game",
    "margin",
    "margin_scaled",
    "period",
    "scoring_run_5min",
    "home_team_fouls",
    "away_team_fouls",
    "pregame",
]


# ---- clean the play by play ----


def clean_plays(events, game):
    df = events.copy()
    for col in ["game_id", "season", "home_team_id", "away_team_id", "home_team", "away_team"]:
        df[col] = game[col]
    df["home_win"] = game.get("home_win")

    # actionNumber can be out of order and that leaks later scores
    df = df.sort_values("actionId").reset_index(drop=True)

    # clock looks like PT11M47.80S
    clock = df["clock"].astype(str).str.extract(r"^PT(?:(\d+)M)?([\d.]+)S$").astype(float)
    df["clock_seconds"] = clock[0].fillna(0) * 60 + clock[1]

    # many rows have no score so carry the last one forward
    df["home_score"] = pd.to_numeric(df["scoreHome"], errors="coerce").ffill().fillna(0)
    df["away_score"] = pd.to_numeric(df["scoreAway"], errors="coerce").ffill().fillna(0)
    return df


# ---- in game features ----


def add_scoring_run(game_df):
    # margin change since about 5 min of game clock ago
    g = game_df.sort_values("actionId").copy()
    elapsed = g["game_elapsed"].to_numpy()
    margins = g["margin"].to_numpy()
    before = np.searchsorted(elapsed, elapsed - 300, side="right") - 1
    g["scoring_run_5min"] = np.where(before >= 0, margins - margins[before], 0.0)
    return g


def add_team_fouls(events_df):
    df = events_df.sort_values(["game_id", "actionId"]).copy()

    # play text has T3 for the third team foul and PN for the penalty
    code = df["description"].str.extract(r"\(P\d+\.(T\d|PN)\)")[0]
    code = code.where(df["actionType"] == "Foul")
    count = pd.to_numeric(code.str.replace("PN", "T5").str[1:])

    for side in ["home", "away"]:
        side_count = count.where(df["teamId"] == df[f"{side}_team_id"])
        # carry forward inside the period because fouls reset each period
        filled = side_count.groupby([df["game_id"], df["period"]]).ffill()
        df[f"{side}_team_fouls"] = filled.fillna(0)
    return df.sort_index()


def add_time_and_margin(plays):
    df = plays.copy()
    period = df["period"]

    # overtime only counts the time left in that overtime
    quarters_left = (4 - period).clip(lower=0)
    df["seconds_remaining_game"] = quarters_left * 720 + df["clock_seconds"]
    regular = (period - 1) * 720 + (720 - df["clock_seconds"])
    overtime = 2880 + (period - 5) * 300 + (300 - df["clock_seconds"])
    df["game_elapsed"] = np.where(period <= 4, regular, overtime)

    # a lead matters more when there is less time left
    df["margin"] = df["home_score"] - df["away_score"]
    df["margin_scaled"] = df["margin"] / np.sqrt(df["seconds_remaining_game"] + 1)
    return df


def add_ingame_features(events_df):
    df = add_time_and_margin(events_df)
    parts = [add_scoring_run(game) for _, game in df.groupby("game_id", sort=False)]
    return add_team_fouls(pd.concat(parts).sort_index())


# ---- elo and rest ----


def elo_win_prob(home_elo, away_elo):
    diff = home_elo + HOME_COURT_ELO - away_elo
    return 1 / (1 + 10 ** (-diff / 400))


def new_season_elo(ratings):
    # teams change over the summer so pull everyone toward 1500
    return {t: elo * SEASON_CARRY + START_ELO * (1 - SEASON_CARRY) for t, elo in ratings.items()}


def run_elo(games_df, start=None):
    # returns the elo before each game and each teams rating at the end
    games = games_df.sort_values(["game_date", "game_id"])
    ratings = dict(start or {})
    rows = []
    season = None

    for game in games.itertuples(index=False):
        if season is not None and game.season != season:
            ratings = new_season_elo(ratings)
        season = game.season

        home_elo = ratings.get(game.home_team_id, START_ELO)
        away_elo = ratings.get(game.away_team_id, START_ELO)
        prob = elo_win_prob(home_elo, away_elo)

        # save the rating before learning the result
        rows.append(
            {
                "game_id": game.game_id,
                "elo_diff_home": home_elo + HOME_COURT_ELO - away_elo,
                "elo_home_win_prob": prob,
            }
        )
        change = K_FACTOR * (game.home_win - prob)
        ratings[game.home_team_id] = home_elo + change
        ratings[game.away_team_id] = away_elo - change

    return pd.DataFrame(rows), ratings


def add_rest(games_df):
    out = games_df.copy()
    out["game_date"] = pd.to_datetime(out["game_date"])
    home = out[["game_id", "game_date", "home_team_id"]].rename(columns={"home_team_id": "team"})
    away = out[["game_id", "game_date", "away_team_id"]].rename(columns={"away_team_id": "team"})
    teams = pd.concat([home.assign(side="home"), away.assign(side="away")])
    teams = teams.sort_values(["team", "game_date", "game_id"])

    # days since the last game with 3 for the first game and 7 at most
    days = teams.groupby("team")["game_date"].diff().dt.days
    teams["rest"] = days.fillna(3).clip(0, 7)

    for side in ["home", "away"]:
        rest = teams[teams["side"] == side].set_index("game_id")["rest"]
        out[f"{side}_rest_days"] = out["game_id"].map(rest)
        out[f"{side}_b2b"] = (out[f"{side}_rest_days"] <= 1).astype(int)
    out["rest_diff"] = out["home_rest_days"] - out["away_rest_days"]
    return out


# ---- team form and missing players ----


def add_net_rating(team_logs):
    # points won or lost by per 100 possessions
    opp = team_logs[["GAME_ID", "TEAM_ID", "PTS"]]
    df = team_logs.merge(opp, on="GAME_ID", suffixes=("", "_OPP"))
    df = df[df["TEAM_ID"] != df["TEAM_ID_OPP"]].sort_values(["GAME_DATE", "GAME_ID"])
    possessions = df["FGA"] + 0.44 * df["FTA"] - df["OREB"] + df["TOV"]
    df["net_rating"] = 100 * (df["PTS"] - df["PTS_OPP"]) / possessions
    return df


def missing_players(player_logs):
    # adds up the usual fantasy points of recent players who did not play
    # only regular players count because bench players mostly play in blowouts
    points = defaultdict(lambda: deque(maxlen=LAST_N_GAMES))
    minutes = defaultdict(lambda: deque(maxlen=LAST_N_GAMES))
    team_recent = defaultdict(lambda: deque(maxlen=LAST_N_GAMES))
    season_now = None
    rows = []

    keys = ["GAME_DATE", "GAME_ID", "TEAM_ID", "season"]
    for (_, game_id, team, season), game in player_logs.groupby(keys, sort=True):
        if season != season_now:
            # rosters change so start the team lists again
            team_recent.clear()
            season_now = season

        played = set(game["PLAYER_ID"])
        recent = set().union(*team_recent[team])
        missing = 0
        for player in recent - played:
            if np.mean(minutes[player]) >= MIN_MINUTES:
                missing += np.mean(points[player])
        rows.append({"GAME_ID": game_id, "TEAM_ID": team, "missing_value": missing})

        # update after the game so it only affects later games
        team_recent[team].append(played)
        for row in game.itertuples():
            points[row.PLAYER_ID].append(row.FANTASY_PTS)
            minutes[row.PLAYER_ID].append(row.MIN)

    return pd.DataFrame(rows)


def add_team_features(games_df, team_logs, player_logs):
    team = add_net_rating(team_logs)
    # shift so this game is not in its own average
    team["net_rating"] = team.groupby("TEAM_ID")["net_rating"].transform(
        lambda s: s.shift(1).rolling(LAST_N_GAMES, min_periods=3).mean()
    )
    team = team[["GAME_ID", "TEAM_ID", "net_rating"]]
    team = team.merge(missing_players(player_logs), on=["GAME_ID", "TEAM_ID"], how="left")

    out = games_df.copy()
    for side in ["home", "away"]:
        names = {
            "GAME_ID": "game_id",
            "TEAM_ID": f"{side}_team_id",
            "net_rating": f"{side}_net_rating",
            "missing_value": f"{side}_missing_value",
        }
        out = out.merge(team.rename(columns=names), on=["game_id", f"{side}_team_id"], how="left")
    for col in ["net_rating", "missing_value"]:
        out[f"{col}_diff"] = out[f"home_{col}"] - out[f"away_{col}"]
    return out


# ---- used for training and in the app ----


def pregame_row(home, away, home_out=0, away_out=0, home_rest=2, away_rest=2):
    # inputs for one game that has not started
    return pd.DataFrame(
        [
            {
                "elo_diff_home": home["elo"] + HOME_COURT_ELO - away["elo"],
                "missing_value_diff": home_out - away_out,
                "net_rating_diff": home["net_rating"] - away["net_rating"],
                "rest_diff": home_rest - away_rest,
                "home_b2b": int(home_rest <= 1),
                "away_b2b": int(away_rest <= 1),
            }
        ]
    )


def add_pregame(df, pregame_model):
    out = df.copy()
    # log odds from the pre game model
    out["pregame"] = pregame_model.decision_function(out[PREGAME_FEATURES].fillna(0))
    # team strength matters less as time runs out
    time_left = out["seconds_remaining_game"]
    out["pregame_scaled"] = out["pregame"] * np.sqrt(time_left / 2880)
    out["foul_diff"] = out["home_team_fouls"] - out["away_team_fouls"]
    out["foul_scaled"] = out["foul_diff"] / np.sqrt(time_left + 1)
    return out
