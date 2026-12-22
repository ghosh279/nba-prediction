# download nba data, build the tables and run the sql queries
# python -m src.data          download everything and build the model table
# python -m src.data update   refresh ratings, players and standings for the app
# python -m src.data score    check saved live predictions against real results
# python -m src.data sql      run every query in queries.sql
import json
import random
import re
import sys
import time
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from nba_api.stats.endpoints import (
    LeagueGameFinder,
    LeagueGameLog,
    LeagueStandingsV3,
    PlayByPlayV3,
)

from src.features import (
    ALL_SEASONS,
    CURRENT_SEASON,
    LAST_N_GAMES,
    MIN_MINUTES,
    PBP_SEASONS,
    add_ingame_features,
    add_net_rating,
    add_rest,
    add_team_features,
    add_time_and_margin,
    clean_plays,
    run_elo,
)

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
DEPLOY = Path("data/deploy")
LIVE_LOG = Path("data/live_log.csv")

# live games come from espn because the nba site times out on streamlit cloud
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_TEAMS = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}


def eastern_now():
    # the online app runs in another time zone
    return datetime.now(ZoneInfo("America/New_York"))


def nba_today():
    # late games end after midnight so the day changes at 5 am
    return (eastern_now() - timedelta(hours=5)).date().isoformat()


# ---- download ----


def call_nba(endpoint, tries=5, **kwargs):
    # wait between calls and try again if the nba site blocks us
    for attempt in range(tries):
        try:
            time.sleep(1)
            return endpoint(timeout=60, **kwargs)
        except Exception as error:
            if attempt == tries - 1:
                raise
            print("trying again:", type(error).__name__)
            time.sleep(2**attempt + random.random())


def download_games(season):
    # one row per game with both teams and the final score
    rows = call_nba(
        LeagueGameFinder,
        season_nullable=season,
        season_type_nullable="Regular Season",
        league_id_nullable="00",
    ).get_data_frames()[0]
    rows = rows[rows["WL"].notna()]

    # some neutral site games list both teams as away so those are dropped
    home = rows[rows["MATCHUP"].str.contains(" vs. ", regex=False)]
    away = rows[rows["MATCHUP"].str.contains(" @ ", regex=False)]
    away = away.drop_duplicates("GAME_ID", keep=False)
    both = home.merge(away, on="GAME_ID", suffixes=("_h", "_a"), validate="1:1")
    games = pd.DataFrame(
        {
            "game_id": both["GAME_ID"].astype(str).str.zfill(10),
            "season": season,
            "game_date": both["GAME_DATE_h"],
            "home_team_id": both["TEAM_ID_h"],
            "away_team_id": both["TEAM_ID_a"],
            "home_team": both["TEAM_ABBREVIATION_h"],
            "away_team": both["TEAM_ABBREVIATION_a"],
            "home_pts": both["PTS_h"],
            "away_pts": both["PTS_a"],
            "home_win": (both["WL_h"] == "W").astype(int),
        }
    )
    return games.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def get_games(season):
    path = PROCESSED / "games" / f"season={season}" / "games.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_games(season).to_parquet(path, index=False)
    return pd.read_parquet(path)


def get_logs(season, kind):
    # kind is T for team box scores and P for player box scores
    path = RAW / "box_scores" / f"{kind}_{season}.parquet"
    if path.exists() and season != CURRENT_SEASON:
        return pd.read_parquet(path)

    logs = call_nba(
        LeagueGameLog,
        season=season,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation=kind,
    ).get_data_frames()[0]
    logs["season"] = season
    path.parent.mkdir(parents=True, exist_ok=True)
    logs.to_parquet(path, index=False)
    return logs


def load_logs(kind, seasons):
    logs = pd.concat([get_logs(s, kind) for s in seasons], ignore_index=True)
    return logs.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def get_plays(season, game_id):
    # saved games are skipped so the download can stop and start again
    folder = RAW / "pbp" / f"season={season}"
    path = folder / f"{game_id}.parquet"
    if not path.exists():
        result = call_nba(PlayByPlayV3, game_id=game_id)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{game_id}.json").write_text(json.dumps(result.get_dict()), encoding="utf-8")
        result.get_data_frames()[0].to_parquet(path, index=False)
    return pd.read_parquet(path)


# ---- build the model table ----


def check_quality(events, games):
    last = events.sort_values(["game_id", "actionId"]).groupby("game_id").tail(1)
    last = last[["game_id", "home_score", "away_score"]].merge(games, on="game_id")
    wrong = (last["home_score"] != last["home_pts"]) | (last["away_score"] != last["away_pts"])
    total = events["home_score"] + events["away_score"]
    return {
        "games": len(games),
        "games with plays": events["game_id"].nunique(),
        "rows": len(events),
        "missing clock": int(events["clock_seconds"].isna().sum()),
        "duplicate plays": int(events.duplicated(["game_id", "actionId"]).sum()),
        "wrong final score": int(wrong.sum()),
        "score goes down": int((total.groupby(events["game_id"]).diff() < 0).sum()),
    }


def build_events(season):
    games = get_games(season)
    frames = []
    failed = []
    for i, game in enumerate(games.to_dict("records"), start=1):
        try:
            frames.append(clean_plays(get_plays(season, game["game_id"]), game))
        except Exception as error:
            failed.append((game["game_id"], str(error)))
        if i % 200 == 0:
            print(f"{season} {i}/{len(games)}")

    events = pd.concat(frames, ignore_index=True)
    print(season, check_quality(events, games), "failed:", failed)
    return events


def build_model_table():
    games = pd.concat([get_games(s) for s in ALL_SEASONS], ignore_index=True)
    elo, _ = run_elo(games)
    info = add_rest(games).merge(elo, on="game_id")
    info = add_team_features(info, load_logs("T", ALL_SEASONS), load_logs("P", ALL_SEASONS))
    info = info.drop(columns=[c for c in games.columns if c != "game_id"])

    events = pd.concat([build_events(s) for s in PBP_SEASONS], ignore_index=True)
    table = add_ingame_features(events.merge(info, on="game_id", how="left"))
    table.to_parquet(PROCESSED / "modeling_table.parquet", index=False)
    print("saved", table.shape)


# ---- files for the app ----


def update_app_files(today=None, out_dir=DEPLOY):
    # skip today because games may not be finished
    today = today or nba_today()
    seasons = ALL_SEASONS + [CURRENT_SEASON]

    # this season is only for ratings and never for training
    current = download_games(CURRENT_SEASON)
    current = current[current["game_date"] < today]
    games = pd.concat([get_games(s) for s in ALL_SEASONS] + [current], ignore_index=True)
    _, ratings = run_elo(games)

    logs = load_logs("T", seasons)
    logs = add_net_rating(logs[logs["GAME_DATE"] < today])
    form = logs.groupby("TEAM_ID").tail(LAST_N_GAMES).groupby("TEAM_ID")
    teams = form.agg(
        team=("TEAM_ABBREVIATION", "last"),
        net_rating=("net_rating", "mean"),
        last_game=("GAME_DATE", "max"),
    ).reset_index(names="team_id")
    teams["elo"] = teams["team_id"].map(ratings)
    teams["as_of"] = current["game_date"].max()

    standings = call_nba(LeagueStandingsV3, season=CURRENT_SEASON).get_data_frames()[0]
    names = {
        "TeamID": "team_id",
        "Conference": "conference",
        "PlayoffRank": "rank",
        "TeamCity": "city",
        "TeamName": "name",
        "WINS": "wins",
        "LOSSES": "losses",
        "WinPCT": "win_pct",
        "ConferenceGamesBack": "games_back",
        "L10": "last_10",
        "strCurrentStreak": "streak",
    }
    teams = teams.merge(standings[list(names)].rename(columns=names), on="team_id")
    teams.to_parquet(out_dir / "teams.parquet", index=False)

    # regular players from each teams last 10 games
    logs = load_logs("P", seasons)
    logs = logs[logs["GAME_DATE"] < today]
    usual = logs.groupby("PLAYER_ID").tail(LAST_N_GAMES).groupby("PLAYER_ID")
    usual = usual.agg(
        player=("PLAYER_NAME", "last"),
        team_now=("TEAM_ID", "last"),
        minutes=("MIN", "mean"),
        value=("FANTASY_PTS", "mean"),
    )
    this_season = logs[logs["season"] == CURRENT_SEASON]
    game_number = this_season.groupby("TEAM_ID")["GAME_DATE"].rank("dense", ascending=False)
    recent = this_season[game_number <= LAST_N_GAMES]
    players = recent.groupby(["TEAM_ID", "PLAYER_ID"], as_index=False)["GAME_DATE"].max()
    players.columns = ["team_id", "player_id", "last_played"]
    players = players.merge(usual, left_on="player_id", right_index=True)
    players = players[players["minutes"] >= MIN_MINUTES]

    # players who left still count as missing for their old team like in training
    players["left_team"] = players["team_now"] != players["team_id"]
    players["missed_last_game"] = players["last_played"] < players["team_id"].map(
        teams.set_index("team_id")["last_game"]
    )
    players = players.sort_values("value", ascending=False)
    players.to_parquet(out_dir / "players.parquet", index=False)
    print(f"{len(current)} games this season, app files are current through {teams['as_of'].iloc[0]}")


# ---- live games ----


def get_espn(page, **params):
    response = requests.get(f"{ESPN}/{page}", params=params, timeout=15)
    response.raise_for_status()
    return response.json()


def get_todays_games(day=None):
    day = day or nba_today()
    rows = []
    for event in get_espn("scoreboard", dates=day.replace("-", ""))["events"]:
        status = event["status"]["type"]
        row = {"game_id": event["id"], "game_date": day}
        row["status"] = status["shortDetail"]
        row["state"] = status["state"]
        for team in event["competitions"][0]["competitors"]:
            side = team["homeAway"]
            name = team["team"]["abbreviation"]
            row[f"{side}_team"] = ESPN_TEAMS.get(name, name)
            row[f"{side}_id"] = team["team"]["id"]
        rows.append(row)
    return pd.DataFrame(rows)


def simple_name(name):
    # espn and the nba write accents and dots differently
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return name.lower().replace(".", "").replace("'", "").replace("-", " ")


def clock_to_seconds(text):
    # looks like 5:24 or 39.6
    minutes, _, seconds = text.rpartition(":")
    return int(minutes or 0) * 60 + float(seconds)


def is_team_foul(kind):
    kind = kind.lower()
    skip = ["offensive", "technical", "turnover"]
    return "foul" in kind and not any(word in kind for word in skip)


def get_live_game(game):
    # returns the plays so far and the names of players who are out
    data = get_espn("summary", event=game["game_id"])
    out = set()
    for team in data.get("injuries", []):
        for player in team["injuries"]:
            if player["status"] == "Out":
                out.add(simple_name(player["athlete"]["displayName"]))

    rows = []
    for play in data.get("plays", []):
        foul_team = play.get("team", {}).get("id") if is_team_foul(play["type"]["text"]) else None
        rows.append(
            {
                "period": play["period"]["number"],
                "clock_seconds": clock_to_seconds(play["clock"]["displayValue"]),
                "home_score": play["homeScore"],
                "away_score": play["awayScore"],
                "home_team_fouls": int(foul_team == game["home_id"]),
                "away_team_fouls": int(foul_team == game["away_id"]),
                "description": play.get("text", ""),
            }
        )
    if not rows:
        return pd.DataFrame(), out

    plays = add_time_and_margin(pd.DataFrame(rows))
    # count fouls in each quarter and stop at 5 like the training data
    for col in ["home_team_fouls", "away_team_fouls"]:
        plays[col] = plays.groupby("period")[col].cumsum().clip(upper=5)
    return plays, out


def save_live_prediction(row):
    LIVE_LOG.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(LIVE_LOG, mode="a", header=not LIVE_LOG.exists(), index=False)


def score_live_predictions():
    # the clock can stop so only count each moment once
    log = pd.read_csv(LIVE_LOG)
    log = log.drop_duplicates(["game_date", "home_team", "period", "clock_seconds"], keep="last")
    results = download_games(CURRENT_SEASON)
    results = results[results["game_date"] < nba_today()]
    keys = ["game_date", "home_team", "away_team"]
    log = log.merge(results[keys + ["home_win"]], on=keys)
    if len(log) == 0:
        print("no finished games in the log yet")
        return
    error = (log["home_prob"] - log["home_win"]) ** 2
    print(f"{len(log[keys].drop_duplicates())} games, {len(log)} predictions, brier {error.mean():.3f}")


# ---- sql ----


def connect():
    # only needed for the sql queries and not for the app
    import duckdb

    tables = {
        "events": PROCESSED / "modeling_table.parquet",
        "games": PROCESSED / "games" / "*" / "games.parquet",
        "predictions": PROCESSED / "test_predictions.parquet",
    }
    con = duckdb.connect()
    con.execute("CREATE SCHEMA winprob")
    for name, path in tables.items():
        con.execute(
            f"CREATE VIEW winprob.{name} AS SELECT * FROM "
            f"read_parquet('{path.as_posix()}', hive_partitioning = false)"
        )
    return con


def load_queries(path="queries.sql"):
    # each query starts with a line like -- name: home_win_rate
    parts = re.split(r"^-- name: (\w+)\n", Path(path).read_text(encoding="utf-8"), flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def run_query(con, name):
    return con.execute(load_queries()[name]).df()


def run_all_queries():
    con = connect()
    for name in load_queries():
        result = run_query(con, name)
        print(f"\n{name}: {len(result)} rows")
        print(result.head(10).to_string(index=False))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "build"
    steps = {
        "build": build_model_table,
        "update": update_app_files,
        "score": score_live_predictions,
        "sql": run_all_queries,
    }
    steps[command]()
