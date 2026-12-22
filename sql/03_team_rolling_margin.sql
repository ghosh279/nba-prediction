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
