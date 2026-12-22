-- home win rate each season
SELECT
  season,
  AVG(home_win) AS home_win_rate,
  COUNT(*) AS games
FROM winprob.games
GROUP BY season
ORDER BY season;