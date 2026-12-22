import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.elo import expected_home_win_prob
from src.predict import FEATURES, apply_calibrator, predict_logistic

deploy_dir = ROOT / "data" / "deploy"
model_dir = ROOT / "data" / "models"

st.set_page_config(page_title="NBA Win Probability", layout="wide")
st.title("NBA Win Probability")
st.caption(
    "Not a betting tool. Not affiliated with the NBA. "
    "This will not match ESPN's win probability model."
)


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
    logistic = joblib.load(model_dir / "logistic_model.joblib")
    calibrator = joblib.load(model_dir / "calibrator.joblib")
    return lgbm, logistic, calibrator


def predict_probs(df):
    lgbm, logistic, calibrator = load_models()
    out = df.copy()
    out["prob_logistic"] = predict_logistic(
        logistic, ["margin", "seconds_remaining_game"], out
    )
    raw = lgbm.predict_proba(out[FEATURES])[:, 1]
    out["prob_home"] = apply_calibrator(calibrator, raw)
    return out


def format_clock(seconds):
    # 47.8 seconds becomes 0:47
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def show_replay(plays, schedule):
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

    scored = predict_probs(plays[plays["game_id"] == game_id].sort_values("actionId"))
    home = scored["home_team"].iloc[0]
    away = scored["away_team"].iloc[0]
    last = scored.iloc[-1]

    st.subheader(f"{away} at {home}")
    st.write(
        f"Final score: **{away} {int(last['away_score'])}, "
        f"{home} {int(last['home_score'])}**"
    )

    # keep the last play at each clock time
    line = scored.groupby("game_elapsed", as_index=False).tail(1)
    chart_data = pd.DataFrame(
        {
            "minutes": line["game_elapsed"] / 60,
            "LightGBM": line["prob_home"],
            "Logistic": line["prob_logistic"],
        }
    ).melt("minutes", var_name="model", value_name="prob")

    # drawn in the browser so there is no image file to load
    lines = (
        alt.Chart(chart_data)
        .mark_line()
        .encode(
            x=alt.X("minutes:Q", title="Minutes played"),
            y=alt.Y(
                "prob:Q",
                title=f"{home} win probability",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%"),
            ),
            color=alt.Color("model:N", title="Model"),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("minutes:Q", title="Minutes played", format=".1f"),
                alt.Tooltip("prob:Q", title=f"{home} win", format=".0%"),
            ],
        )
    )
    half = (
        alt.Chart(pd.DataFrame({"prob": [0.5]}))
        .mark_rule(color="gray", strokeDash=[4, 4])
        .encode(y="prob:Q")
    )
    st.altair_chart((lines + half).properties(height=350), width="stretch")

    st.write("Last 15 plays")
    table = scored.tail(15)
    table = pd.DataFrame(
        {
            "Quarter": table["period"],
            "Time left": table["clock_seconds"].map(format_clock),
            away: table["away_score"].astype(int),
            home: table["home_score"].astype(int),
            f"{home} win %": (table["prob_home"] * 100).round(1),
            "Play": table["description"],
        }
    )
    st.dataframe(table, width="stretch", hide_index=True)


def show_pregame(elo):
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
        f"Team ratings are from {elo['as_of_date'].iloc[0]}, the end of the "
        f"{elo['season'].iloc[0]} regular season. They do not include trades, "
        "injuries or newer games."
    )

    st.write("Team Elo ratings")
    st.dataframe(elo[["team", "elo"]].round(0), hide_index=True)


plays, schedule, elo = load_data()
mode = st.sidebar.selectbox("Mode", ["Replay past game", "Pre-game forecast"])

if mode == "Replay past game":
    show_replay(plays, schedule)
else:
    show_pregame(elo)
