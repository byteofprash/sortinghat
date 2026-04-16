-- interaction_matrix.sql
-- Builds the weighted customer × campaign interaction matrix.
--
-- Signal weights (injected as query parameters by BigQueryLoader.run_sql_file()):
--   {redemption_weight}  default 3.0  — strong signal: customer actually used the offer
--   {cart_weight}        default 1.0  — weak signal: offer appeared in session effects
--   {project_id}, {dataset}, {lookback_days}
--
-- Output table: customer_offer_interactions
-- Required columns for BQ ML MATRIX_FACTORIZATION: customer_id, campaign_id, rating

CREATE OR REPLACE TABLE `{project_id}.{dataset}.customer_offer_interactions` AS

WITH

-- Strong signal: customer redeemed a coupon that belongs to a campaign.
-- sessions_raw.coupon_codes is stored as a JSON array string: '["SUMMER10","SAVE5"]'
-- We unnest and join to campaigns_raw.coupon_code to resolve campaign_id.
redemptions AS (
  SELECT
    s.customer_profile_id                      AS customer_id,
    cr.id                                      AS campaign_id,
    COUNT(*)                                   AS redemption_count
  FROM `{project_id}.{dataset}.sessions_raw` s
  CROSS JOIN UNNEST(JSON_VALUE_ARRAY(s.coupon_codes)) AS used_coupon
  JOIN `{project_id}.{dataset}.campaigns_raw` cr
    ON LOWER(used_coupon) = LOWER(cr.coupon_code)
  WHERE s.customer_profile_id IS NOT NULL
    AND s.state = 'closed'
    AND DATE(s.created) >= DATE_SUB(CURRENT_DATE(), INTERVAL {lookback_days} DAY)
  GROUP BY 1, 2
),

-- Weak implicit signal: a campaign's effect was applied during a session even if
-- the customer did not explicitly use a coupon (e.g. automatic promotions).
-- sessions_raw.effects_json stores the Talon.one effects array as a JSON string.
-- Each effect object has a campaignId field.
cart_touches AS (
  SELECT
    s.customer_profile_id                                   AS customer_id,
    CAST(JSON_VALUE(effect, '$.campaignId') AS INT64)       AS campaign_id,
    COUNT(*)                                                AS cart_count
  FROM `{project_id}.{dataset}.sessions_raw` s
  CROSS JOIN UNNEST(JSON_QUERY_ARRAY(s.effects_json)) AS effect
  WHERE s.customer_profile_id IS NOT NULL
    AND JSON_VALUE(effect, '$.campaignId') IS NOT NULL
    AND DATE(s.created) >= DATE_SUB(CURRENT_DATE(), INTERVAL {lookback_days} DAY)
  GROUP BY 1, 2
),

-- Merge both signals; a customer may have redemptions, cart touches, or both.
combined AS (
  SELECT
    COALESCE(r.customer_id,  c.customer_id)  AS customer_id,
    COALESCE(r.campaign_id,  c.campaign_id)  AS campaign_id,
    COALESCE(r.redemption_count, 0)          AS redemptions,
    COALESCE(c.cart_count, 0)                AS cart_touches
  FROM redemptions r
  FULL OUTER JOIN cart_touches c
    USING (customer_id, campaign_id)
)

SELECT
  customer_id,
  campaign_id,
  -- Composite implicit confidence weight fed to BQ ML WALS
  ({redemption_weight} * redemptions) + ({cart_weight} * cart_touches) AS rating,
  redemptions,
  cart_touches,
  CURRENT_TIMESTAMP() AS interaction_ts
FROM combined
WHERE customer_id  IS NOT NULL
  AND campaign_id  IS NOT NULL
  AND ({redemption_weight} * redemptions) + ({cart_weight} * cart_touches) > 0
