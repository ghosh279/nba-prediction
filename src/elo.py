import pandas as pd

START_ELO = 1500.0
K_FACTOR = 20.0
HOME_COURT_ELO = 68.0
SEASON_CARRY = 0.75


def regress_elo_between_seasons(ratings):
    # pull last year rating toward 1500 teams change year to year
    for team_id in ratings:
        ratings[team_id] = ratings[team_id] * SEASON_CARRY + START_ELO * (1 - SEASON_CARRY)


def expected_home_win_prob(home_elo, away_elo):
    diff = home_elo + HOME_COURT_ELO - away_elo
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def run_elo(games_df):
    # returns pre game history and each teams rating after its last game
    games = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    ratings = {}
    rows = []
    current_season = None

    for game in games.itertuples(index=False):
        if current_season is not None and game.season != current_season:
            regress_elo_between_seasons(ratings)
        current_season = game.season

        home_elo = ratings.get(game.home_team_id, START_ELO)
        away_elo = ratings.get(game.away_team_id, START_ELO)

        # save pre game elo before we learn this games result
        rows.append(
            {
                "game_id": game.game_id,
                "home_elo_pre": home_elo,
                "away_elo_pre": away_elo,
                "elo_diff_home": home_elo + HOME_COURT_ELO - away_elo,
                "elo_home_win_prob": expected_home_win_prob(home_elo, away_elo),
            }
        )

        if game.home_pts == game.away_pts:
            home_result = 0.5
        elif game.home_pts > game.away_pts:
            home_result = 1.0
        else:
            home_result = 0.0

        exp_home = expected_home_win_prob(home_elo, away_elo)
        ratings[game.home_team_id] = home_elo + K_FACTOR * (home_result - exp_home)
        ratings[game.away_team_id] = away_elo + K_FACTOR * ((1 - home_result) - (1 - exp_home))

    return pd.DataFrame(rows), ratings


def build_elo_history(games_df):
    history, _ = run_elo(games_df)
    return history