-- default_ranking.sql
-- Pre-computes a globally-sorted list of all active offers.
-- This is served to ALL customers who have no interaction history (cold-start).
-- The list is the same for every cold-start customer — consistent and curated,
-- not random.
--
-- Composite score formula (weights from config, substituted as placeholders):
--   {popularity_weight}  × normalised global interaction weight   (demand signal)
--   {discount_weight}    × normalised discount value             (attractiveness)
--   {urgency_weight}     × (1 - normalised days until expiry)    (scarcity signal)
--
-- Placeholders: {project_id}, {dataset},
--               {popularity_weight}, {discount_weight}, {urgency_weight}

CREATE OR REPLACE TABLE `{project_id}.{dataset}.default_offer_ranking` AS

WITH

popularity AS (
  SELECT
    campaign_id,
    COALESCE(SUM(rating), 0.0)              AS total_weight,
    COALESCE(COUNT(DISTINCT customer_id), 0) AS unique_customers,
    COALESCE(SUM(redemptions), 0)           AS total_redemptions
  FROM `{project_id}.{dataset}.customer_offer_interactions`
  GROUP BY campaign_id
),

max_vals AS (
  SELECT MAX(total_weight) AS max_weight
  FROM popularity
)

SELECT
  of.campaign_id,
  of.campaign_name,
  of.discount_type,
  of.discount_value,
  of.min_spend,
  of.days_until_expiry,
  of.is_active,
  oc.cluster_id,
  COALESCE(p.total_weight, 0.0)       AS popularity_weight_raw,
  COALESCE(p.unique_customers, 0)     AS unique_customers,
  COALESCE(p.total_redemptions, 0)    AS total_redemptions,

  -- Composite default score — higher is better
  ROUND(
    {popularity_weight} * SAFE_DIVIDE(COALESCE(p.total_weight, 0.0), NULLIF(mv.max_weight, 0))
    + {discount_weight}  * COALESCE(of.discount_value_norm, 0.0)
    + {urgency_weight}   * (1.0 - LEAST(COALESCE(of.days_until_expiry_norm, 0.0), 1.0)),
    6
  ) AS default_score,

  -- Row rank so the serving layer can use LIMIT without re-sorting
  ROW_NUMBER() OVER (ORDER BY
    {popularity_weight} * SAFE_DIVIDE(COALESCE(p.total_weight, 0.0), NULLIF(mv.max_weight, 0))
    + {discount_weight}  * COALESCE(of.discount_value_norm, 0.0)
    + {urgency_weight}   * (1.0 - LEAST(COALESCE(of.days_until_expiry_norm, 0.0), 1.0))
    DESC
  ) AS rank,

  CURRENT_TIMESTAMP() AS computed_at

FROM `{project_id}.{dataset}.offer_features` of
LEFT JOIN `{project_id}.{dataset}.offer_clusters`  oc USING (campaign_id)
LEFT JOIN popularity p                              USING (campaign_id)
CROSS JOIN max_vals mv
WHERE of.is_active = TRUE
ORDER BY rank ASC
