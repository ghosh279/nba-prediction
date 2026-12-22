-- predicted vs actual win rate by bin on test season
WITH binned AS (
  SELECT
    pred_lgbm,
    home_win,
    NTILE(10) OVER (ORDER BY pred_lgbm) AS prob_bin
  FROM winprob.predictions
)
SELECT
  prob_bin,
  AVG(pred_lgbm) AS avg_pred,
  AVG(home_win) AS actual_win_rate,
  COUNT(*) AS n
FROM binned
GROUP BY prob_bin
ORDER BY prob_bin;
