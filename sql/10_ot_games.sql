-- overtime games per season
SELECT
  season,
  COUNT(DISTINCT game_id) AS ot_games
FROM winprob.events
WHERE period > 4
GROUP BY season
ORDER BY season;