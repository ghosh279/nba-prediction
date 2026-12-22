import time

import pandas as pd
from nba_api.stats.endpoints import LeagueGameFinder


def get_regular_season_games(season, pause=1.0):
    # one row per game with both teams and final score
    time.sleep(pause)

    finder = LeagueGameFinder(
        season_nullable=season,
        season_type_nullable="Regular Season",
        league_id_nullable="00",
    )
    team_rows = finder.get_data_frames()[0]

    games = []
    for game_id, grp in team_rows.groupby("GAME_ID"):
        home_rows = grp[grp["MATCHUP"].str.contains(" vs. ", regex=False)]
        away_rows = grp[grp["MATCHUP"].str.contains(" @ ", regex=False)]

        if len(home_rows) != 1 or len(away_rows) != 1:
            continue

        home = home_rows.iloc[0]
        away = away_rows.iloc[0]

        games.append(
            {
                "game_id": str(game_id).zfill(10),
                "season": season,
                "game_date": home["GAME_DATE"],
                "home_team_id": int(home["TEAM_ID"]),
                "away_team_id": int(away["TEAM_ID"]),
                "home_team": home["TEAM_ABBREVIATION"],
                "away_team": away["TEAM_ABBREVIATION"],
                "home_pts": int(home["PTS"]),
                "away_pts": int(away["PTS"]),
                "home_win": int(home["WL"] == "W"),
            }
        )

    out = pd.DataFrame(games)
    out = out.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return out