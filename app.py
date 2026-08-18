import streamlit as st
from nba_api.stats.static import players

from data import get_player_gamelog_with_fallback, MIN_GAMES
from model import train_model, predict_next_game, get_metrics_table


def get_player_display_name(player_name):
    # use the official nba name so "lebron james" shows as "LeBron James"
    matches = players.find_players_by_full_name(player_name)

    if not matches:
        return player_name.title()

    return matches[0]["full_name"]

# Show the title and description
st.title("NBA Player Performance Predictor")
st.write(
    "Enter a player name and next-game details to predict "
    "stats for their upcoming game."
)


# Get the player's data and train the models
@st.cache_data
def load_player_models(player_name, season):

    # Get the player's game data
    df, season_used = get_player_gamelog_with_fallback(
        player_name,
        season=season
    )

    # Make sure there are enough games to train the model
    if df is None or len(df) < MIN_GAMES:
        return None, None, season_used

    # Train the models using the player's game data
    models, df = train_model(df)

    return models, df, season_used


# Get the player's name from the user
player_name = st.text_input(
    "Player Name",
    placeholder="e.g. LeBron James"
)


# Let the user choose which season to use
season = st.selectbox(
    "Season",
    ["2025-26", "2024-25", "2023-24"]
)


# Get information about the player's next game
st.subheader("Next Game Info")


# Create three columns for the inputs
col1, col2, col3 = st.columns(3)


# Ask whether the game is home or away
with col1:
    location = st.selectbox(
        "Home or Away?",
        ["Home", "Away"]
    )


# Ask how many days of rest the player has
with col2:
    rest_days = st.slider(
        "Days of Rest",
        min_value=0,
        max_value=7,
        value=1
    )


# Ask how many minutes the player is expected to play
with col3:
    minutes = st.slider(
        "Expected Minutes",
        min_value=10,
        max_value=48,
        value=34
    )


# Convert Home/Away into a number the model can use
is_home = 1 if location == "Home" else 0


# Run the prediction when the user clicks the button
if st.button("Predict"):

    # Make sure the user entered a player name
    if player_name == "":
        st.warning("Please enter a player name first")

    else:

        display_name = get_player_display_name(player_name)

        # Show a loading message while getting the data
        with st.spinner(
            f"Getting {display_name}'s game data..."
        ):

            models, df, season_used = load_player_models(
                player_name,
                season
            )


        # Check if there was enough data
        if models is None:

            st.error(
                f"Not enough games found for {display_name}. "
                "Try another player or an earlier season."
            )

        else:

            # Tell the user if a different season was used
            if season_used != season:

                st.info(
                    f"{season} didn't have enough games, so we used "
                    f"{season_used} instead ({len(df)} games)."
                )

            else:

                st.caption(
                    f"Using {season_used} season data "
                    f"({len(df)} games)"
                )


            # Predict the player's stats for the next game
            results = predict_next_game(
                models,
                df,
                is_home,
                rest_days,
                minutes
            )


            # Show the predicted stats
            st.subheader(
                f"Predicted Stats for {display_name}"
            )


            # Create three columns for the predictions
            col1, col2, col3 = st.columns(3)


            # Show points and rebounds
            with col1:

                st.metric(
                    "Points",
                    results["Points"]
                )

                st.metric(
                    "Rebounds",
                    results["Rebounds"]
                )


            # Show assists and blocks
            with col2:

                st.metric(
                    "Assists",
                    results["Assists"]
                )

                st.metric(
                    "Blocks",
                    results["Blocks"]
                )


            # Show steals and field goal percentage
            with col3:

                st.metric(
                    "Steals",
                    results["Steals"]
                )

                st.metric(
                    "Field Goal %",
                    f"{results['Field Goal %'] * 100:.1f}%"
                )


            # Show how well the models performed
            st.subheader("Model Evaluation")


            # Get the model evaluation results
            metrics_df = get_metrics_table(models)

            # Display the evaluation results
            st.dataframe(
                metrics_df,
                use_container_width=True
            )


            # Show the player's most recent games
            st.subheader("Last 10 Games")


            # Select the columns we want to display
            recent = df[
                [
                    "GAME_DATE",
                    "MATCHUP",
                    "PTS",
                    "REB",
                    "AST",
                    "BLK",
                    "STL",
                    "FG_PCT"
                ]
            ].tail(10)


            # Put the newest game at the top
            recent = recent.sort_values(
                "GAME_DATE",
                ascending=False
            )


            # Display the recent games
            st.dataframe(
                recent,
                use_container_width=True
            )