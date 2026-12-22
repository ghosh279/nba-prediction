import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.elo import expected_home_win_prob
from src.predict import FEATURES, apply_calibrator

deploy_dir = ROOT / "data" / "deploy"
model_dir = ROOT / "data" / "models"

st.set_page_config(page_title="NBA Win Probability", layout="wide")
st.title("NBA Win Probability")


@st.cache_data
def load_data():
    # small files so the app can run on free hosting
    plays = pd.read_parquet(deploy_dir / "replay_sample.parquet")
    schedule = pd.read_parquet(deploy_dir / "test_schedule.parquet")
    elo = pd.read_parquet(deploy_dir / "team_elo_snapshot.parquet")
    return plays, schedule, elo


@st.cache_resource
def load_models():
    lgbm = joblib.load(model_dir / "lgbm_model.joblib")
    calibrator = joblib.load(model_dir / "calibrator.joblib")
    return lgbm, calibrator


def predict_home_win(df):
    lgbm, calibrator = load_models()
    raw = lgbm.predict_proba(df[FEATURES])[:, 1]
    return apply_calibrator(calibrator, raw)


def format_clock(seconds):
    # 47.8 seconds becomes 0:47
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def format_period(period):
    return f"Q{period}" if period <= 4 else f"OT{period - 4}"


def win_chart(game, home, away, winner):
    # keep the last play at each clock time
    line = game.groupby("game_elapsed", as_index=False).tail(1)
    data = pd.DataFrame(
        {
            "minutes": line["game_elapsed"] / 60,
            home: line["prob_home"],
            away: 1 - line["prob_home"],
        }
    ).melt("minutes", var_name="team", value_name="prob")

    last_minute = data["minutes"].max()
    y = alt.Y(
        "prob:Q",
        title="Win probability",
        scale=alt.Scale(domain=[0, 1]),
        axis=alt.Axis(format="%"),
    )
    lines = (
        alt.Chart(data)
        .mark_line()
        .encode(
            x=alt.X(
                "minutes:Q",
                title="Minutes played",
                axis=alt.Axis(values=[0, 12, 24, 36, 48, 53, 58, 63]),
                scale=alt.Scale(domain=[0, last_minute + 4], nice=False),
            ),
            y=y,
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

    # mark who really won at the end of the game
    result = alt.Chart(
        pd.DataFrame({"minutes": [last_minute], "prob": [1.0], "label": [f"{winner} won"]})
    )
    point = result.mark_point(size=120, filled=True, color="green").encode(
        x="minutes:Q", y="prob:Q"
    )
    label = result.mark_text(align="left", dx=10, dy=4, color="green").encode(
        x="minutes:Q", y="prob:Q", text="label:N"
    )
    return (lines + point + label).properties(height=380)


def show_replay(plays, schedule):
    st.write(
        "Pick a finished game to see how each team's chance of winning changed "
        "after every play. The model only sees the game up to that play."
    )

    games = schedule[schedule["game_id"].isin(plays["game_id"])]
    games = games.sort_values("game_date", ascending=False).set_index("game_id")
    game_id = st.sidebar.selectbox(
        "Game",
        games.index,
        format_func=lambda g: (
            f"{games.loc[g, 'game_date']} "
            f"{games.loc[g, 'away_team']} @ {games.loc[g, 'home_team']}"
        ),
    )

    game = plays[plays["game_id"] == game_id].sort_values("actionId").copy()
    game["prob_home"] = predict_home_win(game)
    home = game["home_team"].iloc[0]
    away = game["away_team"].iloc[0]
    last = game.iloc[-1]
    winner = home if last["home_win"] == 1 else away

    st.subheader(f"{away} at {home}")
    st.write(
        f"Final score: **{away} {int(last['away_score'])}, "
        f"{home} {int(last['home_score'])}**"
    )
    st.altair_chart(win_chart(game, home, away, winner), width="stretch")

    st.subheader("Play by play")
    periods = [format_period(p) for p in sorted(game["period"].unique())]
    choice = st.radio("Show", ["All"] + periods, horizontal=True)

    table = pd.DataFrame(
        {
            "Quarter": game["period"].map(format_period),
            "Time left": game["clock_seconds"].map(format_clock),
            away: game["away_score"].astype(int),
            home: game["home_score"].astype(int),
            f"{home} win %": (game["prob_home"] * 100).round(1),
            "Play": game["description"],
        }
    )
    if choice != "All":
        table = table[table["Quarter"] == choice]
    st.caption(f"{len(table)} plays")
    st.dataframe(table, width="stretch", height=450, hide_index=True)


def show_pregame(elo):
    st.write(
        "Pick two teams to see who is favored before the game starts. This uses "
        "Elo ratings, which go up when a team wins and down when it loses."
    )

    ratings = elo.set_index("team")["elo"]
    teams = sorted(ratings.index)
    home = st.sidebar.selectbox("Home team", teams, index=teams.index("BOS"))
    away = st.sidebar.selectbox("Away team", [t for t in teams if t != home])

    # elo beats lightgbm before tip off so use elo here
    prob = expected_home_win_prob(ratings[home], ratings[away])

    st.subheader(f"{away} at {home}")
    left, right = st.columns(2)
    left.metric(f"{home} win probability", f"{prob:.0%}")
    right.metric(f"{away} win probability", f"{1 - prob:.0%}")
    st.caption(
        f"Ratings include games through {elo['as_of_date'].iloc[0]}. "
        "They do not know about injuries or trades."
    )

    st.write("Team ratings (1500 is average)")
    table = elo[["team", "elo"]].rename(columns={"team": "Team", "elo": "Elo"})
    st.dataframe(table.round(0), hide_index=True)


plays, schedule, elo = load_data()
mode = st.sidebar.selectbox("Mode", ["Replay past game", "Pre-game forecast"])

if mode == "Replay past game":
    show_replay(plays, schedule)
else:
    show_pregame(elo)

st.caption(
    "Not a betting tool. Not affiliated with the NBA. "
    "This will not match ESPN's win probability model."
)
