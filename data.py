import time
import pandas as pd
from nba_api.stats.endpoints import playergamelog, leaguedashteamstats
from nba_api.stats.static import players

# settings used in the app
DEFAULT_SEASON = "2025-26"
MIN_GAMES = 3


def get_player_id(player_name):
    # nba_api needs a player id, not just the name
    matches = players.find_players_by_full_name(player_name)

    if not matches:
        return None

    return matches[0]["id"]


def get_player_display_name(player_name):
    # use the official nba name so "lebron james" shows as "LeBron James"
    matches = players.find_players_by_full_name(player_name)

    if not matches:
        return player_name.title()

    return matches[0]["full_name"]


def get_player_gamelog(player_name, season=DEFAULT_SEASON):
    # download one player's game log for a season
    player_id = get_player_id(player_name)

    if player_id is None:
        return None

    try:
        # wait a second so the nba api does not rate limit us
        time.sleep(1)

        gamelog = playergamelog.PlayerGameLog(
            player_id=player_id,
            season=season,
        )

        df = gamelog.get_data_frames()[0]
        return df

    except Exception:
        return None


def get_player_gamelog_with_fallback(player_name, season=DEFAULT_SEASON):
    # try the selected season first
    df = get_player_gamelog(player_name, season)

    if df is not None and len(df) >= MIN_GAMES:
        return df, season

    # if not enough games, try the previous season
    # example: 2025-26 -> 2024-25
    start_year = int(season.split("-")[0])
    prev_season = f"{start_year - 1}-{str(start_year)[-2:]}"

    df_prev = get_player_gamelog(player_name, prev_season)

    if df_prev is not None and len(df_prev) > 0:
        return df_prev, prev_season

    return df, season


def get_team_defense_ratings(season=DEFAULT_SEASON):
    # extra function if we want team defense stats later
    try:
        time.sleep(1)

        defense = leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            measure_type_nullable="Defense",
        )

        df = defense.get_data_frames()[0]
        return df[["TEAM_NAME", "OPP_PTS"]]

    except Exception:
        return None
