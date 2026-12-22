-- run with python -m src.data sql

-- name: margin_by_time_left
-- average home margin by time left
SELECT
  CASE
    WHEN seconds_remaining_game < 120 THEN '0-2 min'
    WHEN seconds_remaining_game < 360 THEN '2-6 min'
    WHEN seconds_remaining_game < 720 THEN '6-12 min'
    WHEN seconds_remaining_game < 1440 THEN '12-24 min'
    ELSE '24-48 min'
  END AS time_bucket,
  AVG(margin) AS avg_home_margin,
  COUNT(*) AS rows
FROM winprob.events
GROUP BY 1
ORDER BY MIN(seconds_remaining_game) DESC;

-- name: scoring_run
-- home margin change over the last 5 min of game time
WITH ranked AS (
  SELECT
    game_id,
    game_elapsed,
    margin,
    scoring_run_5min,
    ROW_NUMBER() OVER (
      PARTITION BY game_id, game_elapsed
      ORDER BY actionId DESC
    ) AS rn
  FROM winprob.events
),
-- keep the last play at each clock time
last_play AS (
  SELECT game_id, game_elapsed, margin, scoring_run_5min
  FROM ranked
  WHERE rn = 1
)
SELECT
  game_id,
  game_elapsed,
  margin,
  COALESCE(
    margin - LAST_VALUE(margin) OVER (
      PARTITION BY game_id
      ORDER BY game_elapsed
      RANGE BETWEEN UNBOUNDED PRECEDING AND 300 PRECEDING
    ),
    0
  ) AS margin_change_5min,
  scoring_run_5min AS python_value
FROM last_play
ORDER BY game_id, game_elapsed;

-- name: team_rolling_margin
-- average point margin over the last 10 games before this one
WITH team_games AS (
  SELECT game_id, season, game_date, home_team AS team, home_pts - away_pts AS margin
  FROM winprob.games
  UNION ALL
  SELECT game_id, season, game_date, away_team, away_pts - home_pts
  FROM winprob.games
)
SELECT
  game_id,
  game_date,
  team,
  AVG(margin) OVER (
    PARTITION BY team, season
    ORDER BY game_date, game_id
    ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
  ) AS margin_last_10
FROM team_games
ORDER BY team, game_date;

-- name: rest_days
-- rest days and back to back flag for each team
WITH team_games AS (
  SELECT game_id, CAST(game_date AS DATE) AS game_date, home_team_id AS team_id, home_team AS team
  FROM winprob.games
  UNION ALL
  SELECT game_id, CAST(game_date AS DATE), away_team_id, away_team
  FROM winprob.games
),
with_prev AS (
  SELECT
    *,
    LAG(game_date) OVER (PARTITION BY team_id ORDER BY game_date, game_id) AS prev_date
  FROM team_games
),
-- first game counts as 3 days and long breaks stop at 7
rest AS (
  SELECT
    game_id,
    game_date,
    team,
    LEAST(COALESCE(game_date - prev_date, 3), 7) AS rest_days
  FROM with_prev
)
SELECT
  *,
  CASE WHEN rest_days <= 1 THEN 1 ELSE 0 END AS is_b2b
FROM rest
ORDER BY team, game_date;

-- name: missing_values
-- count missing values
SELECT
  COUNT(*) AS total_rows,
  SUM(CASE WHEN margin IS NULL THEN 1 ELSE 0 END) AS null_margin_rows,
  SUM(CASE WHEN clock_seconds IS NULL THEN 1 ELSE 0 END) AS null_clock_rows
FROM winprob.events;

-- name: duplicate_plays
-- find plays saved more than once
SELECT game_id, actionId, COUNT(*) AS n
FROM winprob.events
GROUP BY game_id, actionId
HAVING COUNT(*) > 1;

-- name: impossible_clock
-- find bad clock times or negative scores
SELECT *
FROM winprob.events
WHERE clock_seconds < 0
   OR home_score < 0
   OR away_score < 0
   OR (period <= 4 AND clock_seconds > 720)
   OR (period > 4 AND clock_seconds > 300);

-- name: calibration_bins
-- predicted vs actual win rate by bin on test season
WITH binned AS (
  SELECT
    pred_main,
    home_win,
    NTILE(10) OVER (ORDER BY pred_main) AS prob_bin
  FROM winprob.predictions
)
SELECT
  prob_bin,
  AVG(pred_main) AS avg_pred,
  AVG(home_win) AS actual_win_rate,
  COUNT(*) AS n
FROM binned
GROUP BY prob_bin
ORDER BY prob_bin;

-- name: biggest_upsets
-- games where the pre game elo prediction was most wrong
WITH pregame AS (
  SELECT DISTINCT game_id, pred_elo
  FROM winprob.predictions
)
SELECT
  p.game_id,
  g.game_date,
  g.away_team,
  g.home_team,
  g.away_pts,
  g.home_pts,
  p.pred_elo,
  ABS(p.pred_elo - g.home_win) AS abs_error
FROM pregame p
JOIN winprob.games g ON p.game_id = g.game_id
ORDER BY abs_error DESC
LIMIT 25;

-- name: home_win_rate
-- home win rate each season
SELECT
  season,
  AVG(home_win) AS home_win_rate,
  COUNT(*) AS games
FROM winprob.games
GROUP BY season
ORDER BY season;

-- name: overtime_games
-- overtime games per season
SELECT
  season,
  COUNT(DISTINCT game_id) AS ot_games
FROM winprob.events
WHERE period > 4
GROUP BY season
ORDER BY season;
