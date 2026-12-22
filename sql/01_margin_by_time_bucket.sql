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