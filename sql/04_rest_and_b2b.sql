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
