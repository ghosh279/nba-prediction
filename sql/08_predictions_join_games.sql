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
