# which season does what for modeling

# final scores only for elo warmup
ELO_WARMUP_SEASONS = ["2021-22"]

# fit models here
TRAIN_SEASONS = ["2022-23", "2023-24"]

# pick isotonic vs platt only here
CALIBRATE_SEASONS = ["2024-25"]

# report brier and log loss here
TEST_SEASONS = ["2025-26"]

# optional live mode later
LIVE_HOLDOUT_SEASON = "2026-27"

# need play by play download for these
PBP_SEASONS = TRAIN_SEASONS + CALIBRATE_SEASONS + TEST_SEASONS

# game list for elo includes warmup
RESULTS_SEASONS = ELO_WARMUP_SEASONS + PBP_SEASONS


def season_role(season):
    if season in ELO_WARMUP_SEASONS:
        return "elo_warmup"
    if season in TRAIN_SEASONS:
        return "train"
    if season in CALIBRATE_SEASONS:
        return "calibrate"
    if season in TEST_SEASONS:
        return "test"
    if season == LIVE_HOLDOUT_SEASON:
        return "live_holdout"
    return "other"