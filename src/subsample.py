import pandas as pd


def subsample_train_rows(train_df, step_seconds=30):
    # keep one row per 30 seconds of game time
    if step_seconds is None or step_seconds <= 0:
        return train_df

    picked = []

    for _, game_df in train_df.groupby("game_id", sort=False):
        g = game_df.sort_values("actionId").copy()
        g["time_bin"] = (g["game_elapsed"] // step_seconds).astype(int)
        g = g.groupby("time_bin", as_index=False).tail(1)
        picked.append(g)

    return pd.concat(picked, ignore_index=True)