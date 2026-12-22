-- check for missing and duplicate rows
SELECT
  COUNT(*) AS total_rows,
  SUM(CASE WHEN margin IS NULL THEN 1 ELSE 0 END) AS null_margin_rows,
  SUM(CASE WHEN clock_seconds IS NULL THEN 1 ELSE 0 END) AS null_clock_rows
FROM winprob.events;

SELECT game_id, actionId, COUNT(*) AS n
FROM winprob.events
GROUP BY game_id, actionId
HAVING COUNT(*) > 1;