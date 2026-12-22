# download nba data, build the tables and run the sql queries
# python -m src.data          download everything and build the model table
# python -m src.data start    save the starting point the app builds on
# python -m src.data score    check saved live predictions against real results
# python -m src.data upload   copy the data to s3
# python -m src.data sql      run every query in queries.sql
import io
import json
import os
import random
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from nba_api.stats.endpoints import (
    LeagueGameFinder,
    LeagueGameLog,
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
    new_season_elo,
    run_elo,
)

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
DEPLOY = Path("data/deploy")
LIVE_LOG = Path("data/live_log.csv")

# this season comes from espn because the nba site times out on streamlit cloud
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_STANDINGS = "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings"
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


# ---- starting point for the app ----


def save_app_start():
    # elo after last season
    past = pd.concat([get_games(s) for s in ALL_SEASONS], ignore_index=True)
    _, ratings = run_elo(past)
    names = past.drop_duplicates("home_team_id", keep="last").set_index("home_team_id")["home_team"]
    start = pd.Series(new_season_elo(ratings)).rename(index=names)
    start.rename_axis("team").reset_index(name="elo").to_parquet(DEPLOY / "start_elo.parquet", index=False)

    # box scores so far, the app gets newer games from espn
    teams = load_logs("T", [ALL_SEASONS[-1], CURRENT_SEASON])
    teams = add_net_rating(teams)[["GAME_ID", "TEAM_ID", "net_rating"]]
    logs = load_logs("P", [ALL_SEASONS[-1], CURRENT_SEASON])
    logs = logs[logs["GAME_DATE"] < nba_today()].merge(teams, on=["GAME_ID", "TEAM_ID"])
    # last season only matters for players with few games so far
    old = logs[logs["season"] != CURRENT_SEASON].groupby("PLAYER_ID").tail(LAST_N_GAMES)
    logs = pd.concat([old, logs[logs["season"] == CURRENT_SEASON]])
    names = {
        "GAME_DATE": "game_date",
        "TEAM_ABBREVIATION": "team",
        "PLAYER_NAME": "player",
        "MIN": "minutes",
        "FANTASY_PTS": "value",
        "net_rating": "net_rating",
        "season": "season",
    }
    logs[list(names)].rename(columns=names).to_parquet(DEPLOY / "box_scores.parquet", index=False)
    print(f"saved {len(logs)} rows through {logs['GAME_DATE'].max()}")


# ---- this season from espn ----


def get_espn(page, **params):
    url = page if page.startswith("http") else f"{ESPN}/{page}"
    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    return response.json()


def team_name(team):
    return ESPN_TEAMS.get(team["abbreviation"], team["abbreviation"])


def simple_name(name):
    # espn and the nba write accents, dots and jr differently
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = name.lower().replace(".", "").replace("'", "").replace("-", " ")
    return re.sub(r" (jr|sr|ii|iii|iv)$", "", name)


def get_season_results(today):
    # every finished regular season game before today
    first = pd.Period(f"{CURRENT_SEASON[:4]}-10")
    rows = []
    for month in pd.period_range(first, pd.Period(today[:7])):
        for event in get_espn("scoreboard", dates=month.strftime("%Y%m"), limit=500)["events"]:
            date = pd.Timestamp(event["date"]).tz_convert("America/New_York").date().isoformat()
            if event["season"]["type"] != 2 or not event["status"]["type"]["completed"]:
                continue
            row = {"game_id": event["id"], "season": CURRENT_SEASON, "game_date": date}
            game = event["competitions"][0]
            # the nba cup final does not count as a regular season game
            if any("Cup Championship" in n.get("headline", "") for n in game.get("notes", [])):
                continue
            for team in game["competitors"]:
                side = team["homeAway"]
                row[f"{side}_team"] = team_name(team["team"])
                row[f"{side}_pts"] = int(team["score"])
            rows.append(row)
    games = pd.DataFrame(rows).drop_duplicates("game_id")
    games["home_win"] = (games["home_pts"] > games["away_pts"]).astype(int)
    return games[games["game_date"] < today].sort_values(["game_date", "game_id"])


@lru_cache(maxsize=2000)
def get_box_score(game_id, game_date):
    # one row per player, finished games do not change so they are kept in memory
    box = get_espn("summary", event=game_id)["boxscore"]
    stats, points = {}, {}
    for team in box["teams"]:
        stat = {x["name"]: x.get("displayValue", "0") for x in team["statistics"]}
        shots = int(stat["fieldGoalsMade-fieldGoalsAttempted"].split("-")[1])
        free_throws = int(stat["freeThrowsMade-freeThrowsAttempted"].split("-")[1])
        lost = int(stat["totalTurnovers"]) - int(stat["offensiveRebounds"])
        stats[team_name(team["team"])] = shots + 0.44 * free_throws + lost

    rows = []
    for team in box["players"]:
        name = team_name(team["team"])
        table = team["statistics"][0]
        for player in table["athletes"]:
            if not player["stats"]:
                continue
            x = dict(zip(table["names"], player["stats"]))
            if x["MIN"] == "--":
                continue
            x = {k: int(x[k]) for k in ["MIN", "PTS", "REB", "AST", "STL", "BLK", "TO"]}
            points[name] = points.get(name, 0) + x["PTS"]
            # same fantasy points formula as the nba
            value = x["PTS"] + 1.2 * x["REB"] + 1.5 * x["AST"] + 3 * (x["STL"] + x["BLK"]) - x["TO"]
            rows.append(
                {
                    "game_date": game_date,
                    "team": name,
                    "player": player["athlete"]["displayName"],
                    "minutes": x["MIN"],
                    "value": value,
                    "season": CURRENT_SEASON,
                }
            )
    df = pd.DataFrame(rows)
    margin = {t: 2 * points[t] - sum(points.values()) for t in points}
    df["net_rating"] = df["team"].map({t: 100 * margin[t] / stats[t] for t in points})
    return df


def get_standings():
    rows = []
    for conference in get_espn(ESPN_STANDINGS, season=int(CURRENT_SEASON[:4]) + 1)["children"]:
        for entry in conference["standings"]["entries"]:
            stat = {x["name"]: x.get("displayValue") for x in entry["stats"]}
            rows.append(
                {
                    "team": team_name(entry["team"]),
                    "full_name": entry["team"]["displayName"],
                    "conference": conference["abbreviation"],
                    "rank": int(stat["playoffSeed"]),
                    "wins": int(stat["wins"]),
                    "losses": int(stat["losses"]),
                    "win_pct": stat["winPercent"],
                    "games_back": stat["gamesBehind"],
                    "last_10": stat["Last Ten Games"],
                    "streak": stat["streak"],
                }
            )
    return pd.DataFrame(rows).set_index("team")


def get_current_teams(today):
    # returns team ratings with standings and the regular players on each team
    games = get_season_results(today)
    start = pd.read_parquet(DEPLOY / "start_elo.parquet").set_index("team")["elo"]
    elo_games = games.rename(columns={"home_team": "home_team_id", "away_team": "away_team_id"})
    _, ratings = run_elo(elo_games, start.to_dict())

    # last 10 games of each team
    sides = []
    for side in ["home", "away"]:
        part = games[["game_id", "game_date", f"{side}_team"]]
        sides.append(part.rename(columns={f"{side}_team": "team"}))
    recent = pd.concat(sides).sort_values(["game_date", "game_id"]).groupby("team").tail(LAST_N_GAMES)

    # only ask espn for games that are not in the saved file
    logs = pd.read_parquet(DEPLOY / "box_scores.parquet")
    logs = logs[logs["game_date"] < today]
    new = recent[recent["game_date"] > logs["game_date"].max()].drop_duplicates("game_id")
    with ThreadPoolExecutor(8) as pool:
        boxes = list(pool.map(get_box_score, new["game_id"], new["game_date"]))
    logs = pd.concat([logs, *boxes], ignore_index=True)
    logs["key"] = logs["player"].map(simple_name)

    recent = logs.merge(recent[["team", "game_date"]], on=["team", "game_date"])
    teams = get_standings()
    teams["elo"] = pd.Series(ratings)
    form = recent.drop_duplicates(["team", "game_date"]).groupby("team")
    teams["net_rating"] = form["net_rating"].mean()
    teams["last_game"] = form["game_date"].max()

    usual = logs.groupby("key").tail(LAST_N_GAMES).groupby("key").agg(
        player=("player", "last"),
        team_now=("team", "last"),
        minutes=("minutes", "mean"),
        value=("value", "mean"),
    )
    players = recent[["team", "key"]].drop_duplicates().merge(usual, left_on="key", right_index=True)
    players = players[players["minutes"] >= MIN_MINUTES]
    # players who left still count as missing for their old team like in training
    players["left_team"] = players["team_now"] != players["team"]
    return teams, players.sort_values("value", ascending=False), games["game_date"].max()


# ---- live games ----


def get_todays_games(day=None):
    day = day or nba_today()
    rows = []
    for event in get_espn("scoreboard", dates=day.replace("-", ""))["events"]:
        status = event["status"]["type"]
        row = {"game_id": event["id"], "game_date": day}
        row["status"] = status["shortDetail"]
        row["state"] = status["state"]
        # skip all star games
        if event["season"]["type"] == 1 or "All-Star" in event["name"]:
            continue
        for team in event["competitions"][0]["competitors"]:
            side = team["homeAway"]
            row[f"{side}_team"] = team_name(team["team"])
            row[f"{side}_id"] = team["team"]["id"]
        rows.append(row)
    return pd.DataFrame(rows)


def clock_to_seconds(text):
    # looks like 5:24 or 39.6
    minutes, _, seconds = text.rpartition(":")
    return int(minutes or 0) * 60 + float(seconds)


def is_team_foul(kind):
    kind = kind.lower()
    skip = ["offensive", "technical", "turnover"]
    return "foul" in kind and not any(word in kind for word in skip)


def get_live_game(game):
    # returns the plays so far and the players who are out with their team
    data = get_espn("summary", event=game["game_id"])
    out = {}
    for team in data.get("injuries", []):
        for player in team["injuries"]:
            if player["status"] == "Out":
                name = player["athlete"]["displayName"]
                out[simple_name(name)] = (team_name(team["team"]), name)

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
    results = get_season_results(nba_today())
    keys = ["game_date", "home_team", "away_team"]
    log = log.merge(results[keys + ["home_win"]], on=keys)
    if len(log) == 0:
        print("no finished games in the log yet")
        return
    error = (log["home_prob"] - log["home_win"]) ** 2
    print(f"{len(log[keys].drop_duplicates())} games, {len(log)} predictions, brier {error.mean():.3f}")


# ---- s3 ----


def upload_to_s3():
    # copies the data to s3, the keys and bucket name come from .env
    import boto3
    from dotenv import load_dotenv

    load_dotenv()
    bucket = os.environ["AWS_S3_BUCKET"]
    s3 = boto3.client("s3")

    # one file per season instead of one per game so there are fewer uploads
    for season in PBP_SEASONS:
        files = sorted((RAW / "pbp" / f"season={season}").glob("*.parquet"))
        plays = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        key = f"raw/pbp/season={season}/plays.parquet"
        buffer = io.BytesIO()
        plays.to_parquet(buffer, index=False)
        s3.put_object(Bucket=bucket, Key=key, Body=buffer.getvalue())
        print(key, len(plays), "rows")

    uploads = {path: f"raw/box_scores/{path.name}" for path in (RAW / "box_scores").glob("*.parquet")}
    for path in PROCESSED.rglob("*.parquet"):
        uploads[path] = f"processed/{path.relative_to(PROCESSED).as_posix()}"
    for path in [*Path("data/results").glob("*"), DEPLOY / "models.joblib"]:
        uploads[path] = f"results/{path.name}"
    for path, key in uploads.items():
        s3.upload_file(str(path), bucket, key)
        print(key)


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
        "start": save_app_start,
        "score": score_live_predictions,
        "upload": upload_to_s3,
        "sql": run_all_queries,
    }
    steps[command]()
