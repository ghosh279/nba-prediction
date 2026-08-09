import streamlit as st
import pandas as pd

from data import get_player_gamelog_with_fallback, MIN_GAMES
from model import train_model, predict_next_game, get_metrics_table


st.title("NBA Player Performance Predictor")
st.write(
    "Enter a player name and next-game details to predict stats for their upcoming game."
)


@st.cache_data(show_spinner=False)
def load_player_models(player_name, season):
    df, season_used = get_player_gamelog_with_fallback(player_name, season=season)

    if df is None or len(df) < MIN_GAMES:
        return None, None, season_used

    models, df = train_model(df)
    return models, df, season_used


player_name = st.text_input("Player Name", placeholder="e.g. Stephen Curry")
season = st.selectbox("Season", ["2025-26", "2024-25", "2023-24"])

st.subheader("Next Game Info")

col1, col2, col3 = st.columns(3)

with col1:
    location = st.selectbox("Home or Away?", ["Home", "Away"])

with col2:
    rest_days = st.slider("Days of Rest", min_value=0, max_value=7, value=1)

with col3:
    minutes = st.slider("Expected Minutes", min_value=10, max_value=48, value=34)

is_home = 1 if location == "Home" else 0

if st.button("Predict"):
    if player_name == "":
        st.warning("Please enter a player name first")
    else:
        with st.spinner(f"Getting {player_name}'s game data..."):
            models, df, season_used = load_player_models(player_name, season)

        if models is None:
            st.error(
                f"Not enough games found for {player_name}. "
                "Try another player or an earlier season."
            )
        else:
            if season_used != season:
                st.info(
                    f"{season} didn't have enough games, so we used "
                    f"{season_used} instead ({len(df)} games)."
                )
            else:
                st.caption(f"Using {season_used} season data ({len(df)} games)")

            results = predict_next_game(models, df, is_home, rest_days, minutes)

            st.subheader(f"Predicted Stats for {player_name}")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Points", results["Points"])
                st.metric("Rebounds", results["Rebounds"])

            with col2:
                st.metric("Assists", results["Assists"])
                st.metric("Blocks", results["Blocks"])

            with col3:
                st.metric("Steals", results["Steals"])
                st.metric("Field Goal %", f"{results['Field Goal %'] * 100:.1f}%")

            st.subheader("Model Evaluation (Test Set)")
            st.write(
                "Baseline = predict the player's last 5-game average. "
                "Lower MAE is better."
            )
            st.dataframe(get_metrics_table(models), use_container_width=True)

            st.subheader("Last 10 Games")
            recent = df[
                ["GAME_DATE", "MATCHUP", "PTS", "REB", "AST", "BLK", "STL", "FG_PCT"]
            ].tail(10)
            recent = recent.sort_values("GAME_DATE", ascending=False)
            st.dataframe(recent, use_container_width=True)
