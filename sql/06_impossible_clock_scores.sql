-- find bad clock times or negative scores
SELECT *
FROM winprob.events
WHERE clock_seconds < 0
   OR home_score < 0
   OR away_score < 0
   OR (period <= 4 AND clock_seconds > 720)
   OR (period > 4 AND clock_seconds > 300);