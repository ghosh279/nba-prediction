import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (
    eastern_now,
    get_current_teams,
    get_live_game,
    get_todays_games,
    nba_today,
    save_live_prediction,
)
from src.features import PREGAME_FEATURES, WIN_FEATURES, add_pregame, pregame_row

DEPLOY = ROOT / "data" / "deploy"

st.set_page_config(page_title="NBA Win Probability", layout="wide")
st.title("NBA Win Probability")


# asks espn for new results at most once an hour
@st.cache_data(ttl=3600, show_spinner="Getting the latest results from ESPN")
def current_teams(today):
    return get_current_teams(today)


def load_teams():
    try:
        return current_teams(nba_today())
    except Exception as error:
        st.warning(f"ESPN did not answer, try again in a minute ({type(error).__name__}).")
        st.stop()


@st.cache_resource
def load_models():
    return joblib.load(DEPLOY / "models.joblib")


def predict_plays(plays):
    models = load_models()
    plays = add_pregame(plays, models["pregame"])
    plays["prob_home"] = models["win"].predict_proba(plays[WIN_FEATURES])[:, 1]
    return plays


def predict_pregame(row):
    return load_models()["pregame"].predict_proba(row[PREGAME_FEATURES])[0, 1]


def format_clock(seconds):
    # 47.8 seconds becomes 0:47
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def format_period(period):
    return f"Q{period}" if period <= 4 else f"OT{period - 4}"


def win_chart(plays, home, away, winner=None):
    # keep the last play at each clock time
    line = plays.groupby("game_elapsed", as_index=False).tail(1)
    data = pd.DataFrame(
        {
            "minutes": line["game_elapsed"] / 60,
            home: line["prob_home"],
            away: 1 - line["prob_home"],
        }
    ).melt("minutes", var_name="team", value_name="prob")
    last_minute = data["minutes"].max()

    # leave the full 48 minutes open during a live game
    end = last_minute + 4 if winner else max(48, last_minute + 1)
    chart = (
        alt.Chart(data)
        .mark_line()
        .encode(
            x=alt.X(
                "minutes:Q",
                title="Minutes played",
                axis=alt.Axis(values=[0, 12, 24, 36, 48, 53, 58, 63]),
                scale=alt.Scale(domain=[0, end], nice=False),
            ),
            y=alt.Y(
                "prob:Q",
                title="Win probability",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%"),
            ),
            color=alt.Color(
                "team:N",
                title="Team",
                scale=alt.Scale(domain=[home, away], range=["#1f77b4", "#ff7f0e"]),
            ),
            tooltip=[
                alt.Tooltip("team:N", title="Team"),
                alt.Tooltip("minutes:Q", title="Minutes played", format=".1f"),
                alt.Tooltip("prob:Q", title="Win probability", format=".0%"),
            ],
        )
    )
    if winner:
        # mark who really won at the end of the game
        result = alt.Chart(
            pd.DataFrame({"minutes": [last_minute], "prob": [1.0], "label": [f"{winner} won"]})
        )
        chart += result.mark_point(size=120, filled=True, color="green").encode(
            x="minutes:Q", y="prob:Q"
        )
        chart += result.mark_text(align="left", dx=10, dy=4, color="green").encode(
            x="minutes:Q", y="prob:Q", text="label:N"
        )
    return chart.properties(height=380)


def show_plays(plays, home, away):
    st.subheader("Play by play")
    periods = [format_period(p) for p in sorted(plays["period"].unique())]
    choice = st.radio("Show", ["All"] + periods, horizontal=True)
    table = pd.DataFrame(
        {
            "Quarter": plays["period"].map(format_period),
            "Time left": plays["clock_seconds"].map(format_clock),
            away: plays["away_score"].astype(int),
            home: plays["home_score"].astype(int),
            f"{away} fouls": plays["away_team_fouls"].astype(int),
            f"{home} fouls": plays["home_team_fouls"].astype(int),
            f"{away} win %": ((1 - plays["prob_home"]) * 100).round(1),
            f"{home} win %": (plays["prob_home"] * 100).round(1),
            "Play": plays["description"],
        }
    )
    if choice != "All":
        table = table[table["Quarter"] == choice]
    st.caption(f"{len(table)} plays. Fouls are team fouls in that quarter and stop at 5.")
    st.dataframe(table, width="stretch", height=450, hide_index=True)


@st.cache_data
def load_replay_games():
    cols = ["game_id", "game_date", "home_team", "away_team"]
    games = pd.read_parquet(DEPLOY / "replay.parquet", columns=cols).drop_duplicates()
    return games.sort_values("game_date", ascending=False).set_index("game_id")


def show_replay():
    st.write(
        "Pick any regular season game from the **2025-2026 season** to see how each "
        "team's chance of winning changed after every play. The model only sees the "
        "game up to that play and was not trained on this season."
    )
    games = load_replay_games()
    team = st.sidebar.selectbox("Team", ["All teams"] + sorted(games["home_team"].unique()))
    if team != "All teams":
        games = games[(games["home_team"] == team) | (games["away_team"] == team)]
    game_id = st.sidebar.selectbox(
        "Game (2025-2026 season)",
        games.index,
        format_func=lambda g: (
            f"{games.loc[g, 'game_date']} "
            f"{games.loc[g, 'away_team']} @ {games.loc[g, 'home_team']}"
        ),
    )

    # only read the plays for this game
    plays = pd.read_parquet(DEPLOY / "replay.parquet", filters=[("game_id", "==", game_id)])
    plays = predict_plays(plays.sort_values("actionId"))
    last = plays.iloc[-1]
    home, away = last["home_team"], last["away_team"]
    winner = home if last["home_win"] == 1 else away

    st.subheader(f"{away} at {home}, {last['game_date']}")
    st.write(
        f"Final score: **{away} {int(last['away_score'])}, "
        f"{home} {int(last['home_score'])}**"
    )
    st.altair_chart(win_chart(plays, home, away, winner), width="stretch")
    show_plays(plays, home, away)


def show_standings():
    teams, _, day = load_teams()
    st.write("Current standings from ESPN. They update by themselves about every hour.")
    names = {
        "rank": "Rank",
        "full_name": "Team",
        "wins": "W",
        "losses": "L",
        "win_pct": "Win %",
        "games_back": "GB",
        "last_10": "Last 10",
        "streak": "Streak",
        "elo": "Elo",
        "net_rating": "Net rating",
    }
    table = teams.round({"elo": 0, "net_rating": 1})
    for tab, conference in zip(st.tabs(["East", "West"]), ["East", "West"]):
        part = table[table["conference"] == conference].sort_values("rank")
        tab.dataframe(
            part[list(names)].rename(columns=names), hide_index=True, height=565
        )
    st.caption(
        f"Elo and net rating include games through {day}. Elo is team strength with 1500 "
        "as average. Net rating is points won or lost by per 100 possessions over the "
        "last 10 games."
    )


# saved for 15 seconds so many visitors do not all call espn
@st.cache_data(ttl=15, show_spinner=False)
def todays_games():
    games = get_todays_games()
    if len(games) == 0:
        return games
    return games.set_index("game_id", drop=False)


@st.cache_data(ttl=15, show_spinner=False)
def live_game(game):
    return get_live_game(game)


def live_pregame(teams, players, game, out):
    # team strength, rest and who is out for one of todays games
    value, rest, names, others = {}, {}, {}, {}
    for side in ["home", "away"]:
        team = teams.loc[game[f"{side}_team"]]
        roster = players[players["team"] == game[f"{side}_team"]]
        is_out = roster["key"].isin(set(out)) & ~roster["left_team"]
        value[side] = roster.loc[is_out | roster["left_team"], "value"].sum()
        names[side] = roster.loc[is_out, "player"].tolist()
        # players out for a long time are already in the team's recent results
        counted = set(roster.loc[is_out, "key"])
        others[side] = [
            name for key, (t, name) in out.items() if t == game[f"{side}_team"] and key not in counted
        ]
        days = (pd.Timestamp(nba_today()) - pd.Timestamp(team["last_game"])).days
        rest[side] = min(max(days, 0), 7)
    row = pregame_row(
        teams.loc[game["home_team"]],
        teams.loc[game["away_team"]],
        value["home"],
        value["away"],
        rest["home"],
        rest["away"],
    )
    return row, names, others


@st.fragment(run_every=20)
def show_live_game(game_id):
    # runs again every 20 seconds
    teams, players, day = load_teams()
    try:
        game = todays_games().loc[game_id].to_dict()
        plays, out = live_game(game)
    except Exception as error:
        st.warning(f"ESPN did not answer, trying again soon ({type(error).__name__}).")
        return
    row, names, others = live_pregame(teams, players, game, out)

    home, away = game["home_team"], game["away_team"]
    st.subheader(f"{away} at {home}: {game['status']}")

    if len(plays) == 0:
        prob = predict_pregame(row)
        st.write("The game has not started, so this is the pre-game forecast.")
    else:
        plays = predict_plays(plays.assign(**row.iloc[0].to_dict()))
        last = plays.iloc[-1]
        prob = last["prob_home"]
        st.write(f"**{away} {int(last['away_score'])}, {home} {int(last['home_score'])}**")

    left, right = st.columns(2)
    left.metric(f"{home} win probability", f"{prob:.0%}")
    right.metric(f"{away} win probability", f"{1 - prob:.0%}")
    for side, team in [("away", away), ("home", home)]:
        st.caption(
            f"**{team} out, counted:** {', '.join(names[side]) or 'none'}. "
            f"**Also out, not counted:** {', '.join(others[side]) or 'none'}."
        )
    st.caption(
        "Counted players played regular minutes in the team's last 10 games. Players who "
        "have been out longer, or rarely play, are not counted because the team's recent "
        "results already show how it plays without them."
    )

    if len(plays) > 0:
        winner = None
        if game["state"] == "post":
            winner = home if last["home_score"] > last["away_score"] else away
        st.altair_chart(win_chart(plays, home, away, winner), width="stretch")
        show_plays(plays.iloc[::-1], home, away)

    # save each live prediction so it can be checked later
    if game["state"] == "in" and len(plays) > 0:
        save_live_prediction(
            {
                "time": eastern_now().isoformat(timespec="seconds"),
                "game_date": game["game_date"],
                "home_team": home,
                "away_team": away,
                "period": int(last["period"]),
                "clock_seconds": last["clock_seconds"],
                "home_score": int(last["home_score"]),
                "away_score": int(last["away_score"]),
                "home_prob": round(float(prob), 4),
            }
        )
    st.caption(
        f"Updated {eastern_now():%I:%M:%S %p} ET with live data from ESPN. "
        f"Team ratings include games through {day}."
    )


def show_live():
    st.write("Follow one of today's games. The page updates every 20 seconds.")
    try:
        games = todays_games()
    except Exception as error:
        st.warning(f"Could not get today's games ({type(error).__name__}).")
        return
    if len(games) == 0:
        st.info("No games today.")
        return
    game_id = st.sidebar.selectbox(
        "Game",
        games.index,
        format_func=lambda g: (
            f"{games.loc[g, 'away_team']} @ {games.loc[g, 'home_team']} "
            f"({games.loc[g, 'status'].strip()})"
        ),
    )
    show_live_game(game_id)


pages = {
    "Live game": show_live,
    "Standings": show_standings,
    "2025-2026 season games": show_replay,
}
pages[st.sidebar.selectbox("Mode", list(pages))]()

st.caption(
    "Not a betting tool. Not affiliated with the NBA. "
    "This will not match ESPN's win probability model."
)
