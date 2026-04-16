-- offer_features.sql
-- Extracts and normalises campaign attributes from campaigns_raw.
-- Output: offer_features table used by K-Means clustering and the serving layer.
--
-- Placeholders substituted by BigQueryLoader.run_sql_file():
--   {project_id}, {dataset}

CREATE OR REPLACE TABLE `{project_id}.{dataset}.offer_features` AS

WITH base AS (
  SELECT
    id                                                        AS campaign_id,
    name                                                      AS campaign_name,
    state,
    TIMESTAMP(start_time)                                     AS start_time,
    TIMESTAMP(end_time)                                       AS end_time,

    -- Budget fields (NULL when unlimited)
    CAST(JSON_VALUE(budget_json, '$.total')     AS FLOAT64)  AS budget_total,
    CAST(JSON_VALUE(budget_json, '$.remaining') AS FLOAT64)  AS budget_remaining,

    -- Discount attributes stored in coupon_settings / attributes JSON
    LOWER(COALESCE(JSON_VALUE(attributes_json, '$.discountType'), 'fixed'))
                                                              AS discount_type,
    COALESCE(
      CAST(JSON_VALUE(attributes_json, '$.discountValue') AS FLOAT64), 0.0
    )                                                         AS discount_value,
    COALESCE(
      CAST(JSON_VALUE(attributes_json, '$.minCartTotal') AS FLOAT64), 0.0
    )                                                         AS min_spend,

    -- Tags stored as a JSON array string: '["electronics","clothing"]'
    LOWER(COALESCE(JSON_VALUE_ARRAY(tags_json), [])[SAFE_OFFSET(0)]) AS tag_0,
    LOWER(COALESCE(JSON_VALUE_ARRAY(tags_json), [])[SAFE_OFFSET(1)]) AS tag_1,
    LOWER(COALESCE(JSON_VALUE_ARRAY(tags_json), [])[SAFE_OFFSET(2)]) AS tag_2,

    tags_json,
    coupon_code,
    loaded_at

  FROM `{project_id}.{dataset}.campaigns_raw`
),

-- Join historical interaction signal (may not exist yet on first run)
popularity AS (
  SELECT
    campaign_id,
    COALESCE(SUM(rating), 0.0)         AS total_interaction_weight,
    COALESCE(COUNT(DISTINCT customer_id), 0) AS unique_customers
  FROM `{project_id}.{dataset}.customer_offer_interactions`
  GROUP BY campaign_id
),

-- Window-based normalisation so all K-Means inputs are in [0, 1]
with_stats AS (
  SELECT
    b.*,
    COALESCE(p.total_interaction_weight, 0.0) AS total_interaction_weight,
    COALESCE(p.unique_customers, 0)           AS unique_customers,
    MAX(b.discount_value) OVER ()             AS _max_discount,
    MAX(b.min_spend)      OVER ()             AS _max_min_spend,
    -- Days until expiry: NULL end_time means no expiry (set to 365 as sentinel)
    COALESCE(
      DATE_DIFF(DATE(b.end_time), CURRENT_DATE(), DAY), 365
    )                                         AS days_until_expiry,
    MAX(
      COALESCE(
        DATE_DIFF(DATE(b.end_time), CURRENT_DATE(), DAY), 365
      )
    ) OVER ()                                 AS _max_days,
    MAX(COALESCE(p.total_interaction_weight, 0.0)) OVER () AS _max_weight
  FROM base b
  LEFT JOIN popularity p USING (campaign_id)
)

SELECT
  campaign_id,
  campaign_name,
  state,
  start_time,
  end_time,
  days_until_expiry,
  budget_total,
  budget_remaining,
  discount_type,
  discount_value,
  min_spend,
  coupon_code,
  total_interaction_weight,
  unique_customers,

  -- is_active: currently enabled, not expired, has remaining budget
  CASE
    WHEN state = 'enabled'
     AND (end_time IS NULL OR end_time > CURRENT_TIMESTAMP())
     AND (budget_remaining IS NULL OR budget_remaining > 0)
    THEN TRUE
    ELSE FALSE
  END AS is_active,

  -- Discount type one-hot flags
  IF(discount_type = 'percentage',    1, 0) AS is_percentage_discount,
  IF(discount_type = 'fixed',         1, 0) AS is_fixed_discount,
  IF(discount_type = 'free_shipping', 1, 0) AS is_free_shipping,
  IF(discount_type = 'bundle',        1, 0) AS is_bundle,

  -- Category flags from tags (check all 3 tag slots)
  IF('electronics' IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_electronics,
  IF('clothing'    IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_clothing,
  IF('food'        IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_food,
  IF('home'        IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_home,
  IF('sports'      IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_sports,
  IF('beauty'      IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_beauty,

  -- Normalised features for K-Means (0–1, COALESCE guards against division by zero)
  SAFE_DIVIDE(discount_value,        NULLIF(_max_discount, 0)) AS discount_value_norm,
  SAFE_DIVIDE(min_spend,             NULLIF(_max_min_spend, 0)) AS min_spend_norm,
  SAFE_DIVIDE(days_until_expiry,     NULLIF(_max_days, 0))     AS days_until_expiry_norm,
  SAFE_DIVIDE(total_interaction_weight, NULLIF(_max_weight, 0)) AS historical_redemption_rate,

  CURRENT_TIMESTAMP() AS feature_ts

FROM with_stats
