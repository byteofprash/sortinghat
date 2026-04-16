-- recommendations.sql
-- Personalised offer scoring query for a single customer.
-- Executed by NBOPredictor._score_via_mf() at serve time.
--
-- BQ ML ML.PREDICT scores all active offers for one customer in a single job.
-- For ~100 active offers this typically completes in 1–3 seconds on a warm slot.
--
-- Placeholders substituted by predictor.py at runtime:
--   {project_id}, {dataset}, {model_id}, {customer_id}, {top_n}
--
-- NOTE: {customer_id} is injected as a literal string (not a query parameter)
-- because BQ ML ML.PREDICT does not support parameterised user/item IDs.
-- The caller (predictor.py) must sanitise customer_id before interpolation.

SELECT
  pred.campaign_id,
  pred.predicted_rating_implicit                    AS score,
  of.campaign_name,
  of.discount_type,
  of.discount_value,
  of.min_spend,
  of.days_until_expiry,
  oc.cluster_id,
  of.cat_electronics,
  of.cat_clothing,
  of.cat_food,
  of.cat_home,
  of.cat_sports,
  of.cat_beauty

FROM ML.PREDICT(
  MODEL `{project_id}.{dataset}.{model_id}`,
  (
    -- Cross join the target customer with every currently active campaign.
    -- BQ ML MF requires a row per (user, item) pair to score.
    SELECT
      '{customer_id}'    AS customer_id,
      of_inner.campaign_id
    FROM `{project_id}.{dataset}.offer_features` AS of_inner
    WHERE of_inner.is_active = TRUE
  )
) AS pred

JOIN `{project_id}.{dataset}.offer_features`  of USING (campaign_id)
JOIN `{project_id}.{dataset}.offer_clusters`  oc USING (campaign_id)

WHERE of.is_active = TRUE
ORDER BY pred.predicted_rating_implicit DESC
LIMIT {top_n}
