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
