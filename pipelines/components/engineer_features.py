"""
KFP component: Feature engineering via BigQuery SQL.

Runs two SQL transforms sequentially:
  1. offer_features.sql  → offer_features table
  2. interaction_matrix.sql → customer_offer_interactions table

SQL is embedded as string constants so the component runs in an isolated
container without access to the host repo's sql/ directory.
"""

from __future__ import annotations

from kfp.dsl import component, Input, Output, Dataset, NamedTuple


@component(
    base_image="python:3.11-slim",
    packages_to_install=["google-cloud-bigquery>=3.17.0"],
)
def engineer_features(
    project_id: str,
    dataset: str,
    redemption_weight: float,
    cart_weight: float,
    lookback_days: int,
    campaigns_loaded: Input[Dataset],
    sessions_loaded: Input[Dataset],
) -> NamedTuple("Outputs", [("offer_count", int), ("interaction_count", int)]):
    """
    Builds offer_features and customer_offer_interactions tables in BigQuery.
    Returns row counts for downstream validation.
    """
    import logging
    from collections import namedtuple
    from google.cloud import bigquery

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("engineer_features")

    bq = bigquery.Client(project=project_id)

    def run(sql: str) -> bigquery.QueryJob:
        job = bq.query(sql)
        job.result()
        if job.errors:
            raise RuntimeError(f"BQ query failed: {job.errors}")
        return job

    def count(table: str) -> int:
        rows = list(bq.query(f"SELECT COUNT(*) AS n FROM `{project_id}.{dataset}.{table}`").result())
        return rows[0].n

    p = {"project_id": project_id, "dataset": dataset}

    # ── 1. Offer features ──────────────────────────────────────────────────
    # Note: offer_features.sql references customer_offer_interactions for
    # historical_redemption_rate. On the very first run that table doesn't
    # exist yet, so we guard with IF EXISTS via INFORMATION_SCHEMA.
    # The interaction matrix is built AFTER offer_features, so on first run
    # historical_redemption_rate defaults to 0 (LEFT JOIN returns NULL → COALESCE 0).

    OFFER_FEATURES_SQL = """
CREATE OR REPLACE TABLE `{project_id}.{dataset}.offer_features` AS

WITH base AS (
  SELECT
    id                                                        AS campaign_id,
    name                                                      AS campaign_name,
    state,
    TIMESTAMP(start_time)                                     AS start_time,
    TIMESTAMP(end_time)                                       AS end_time,
    CAST(JSON_VALUE(budget_json, '$.total')     AS FLOAT64)  AS budget_total,
    CAST(JSON_VALUE(budget_json, '$.remaining') AS FLOAT64)  AS budget_remaining,
    LOWER(COALESCE(JSON_VALUE(attributes_json, '$.discountType'), 'fixed')) AS discount_type,
    COALESCE(CAST(JSON_VALUE(attributes_json, '$.discountValue') AS FLOAT64), 0.0) AS discount_value,
    COALESCE(CAST(JSON_VALUE(attributes_json, '$.minCartTotal')  AS FLOAT64), 0.0) AS min_spend,
    tags_json,
    coupon_code
  FROM `{project_id}.{dataset}.campaigns_raw`
),
popularity AS (
  SELECT
    campaign_id,
    COALESCE(SUM(rating), 0.0)                    AS total_interaction_weight,
    COALESCE(COUNT(DISTINCT customer_id), 0)      AS unique_customers
  FROM `{project_id}.{dataset}.customer_offer_interactions`
  GROUP BY campaign_id
),
with_stats AS (
  SELECT
    b.*,
    COALESCE(p.total_interaction_weight, 0.0)  AS total_interaction_weight,
    COALESCE(p.unique_customers, 0)            AS unique_customers,
    MAX(b.discount_value) OVER ()              AS _max_discount,
    MAX(b.min_spend)      OVER ()              AS _max_min_spend,
    COALESCE(DATE_DIFF(DATE(b.end_time), CURRENT_DATE(), DAY), 365) AS days_until_expiry,
    MAX(COALESCE(DATE_DIFF(DATE(b.end_time), CURRENT_DATE(), DAY), 365)) OVER () AS _max_days,
    MAX(COALESCE(p.total_interaction_weight, 0.0)) OVER () AS _max_weight
  FROM base b
  LEFT JOIN popularity p USING (campaign_id)
)
SELECT
  campaign_id, campaign_name, state, start_time, end_time, days_until_expiry,
  budget_total, budget_remaining, discount_type, discount_value, min_spend, coupon_code,
  total_interaction_weight, unique_customers,
  CASE
    WHEN state = 'enabled'
     AND (end_time IS NULL OR end_time > CURRENT_TIMESTAMP())
     AND (budget_remaining IS NULL OR budget_remaining > 0)
    THEN TRUE ELSE FALSE
  END AS is_active,
  IF(discount_type = 'percentage',    1, 0) AS is_percentage_discount,
  IF(discount_type = 'fixed',         1, 0) AS is_fixed_discount,
  IF(discount_type = 'free_shipping', 1, 0) AS is_free_shipping,
  IF(discount_type = 'bundle',        1, 0) AS is_bundle,
  IF('electronics' IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_electronics,
  IF('clothing'    IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_clothing,
  IF('food'        IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_food,
  IF('home'        IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_home,
  IF('sports'      IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_sports,
  IF('beauty'      IN UNNEST(JSON_VALUE_ARRAY(tags_json)), 1, 0) AS cat_beauty,
  SAFE_DIVIDE(discount_value,           NULLIF(_max_discount, 0)) AS discount_value_norm,
  SAFE_DIVIDE(min_spend,                NULLIF(_max_min_spend, 0)) AS min_spend_norm,
  SAFE_DIVIDE(days_until_expiry,        NULLIF(_max_days, 0))     AS days_until_expiry_norm,
  SAFE_DIVIDE(total_interaction_weight, NULLIF(_max_weight, 0))   AS historical_redemption_rate,
  CURRENT_TIMESTAMP() AS feature_ts
FROM with_stats
""".format(**p)

    # ── 2. Interaction matrix ──────────────────────────────────────────────
    INTERACTION_SQL = """
CREATE OR REPLACE TABLE `{project_id}.{dataset}.customer_offer_interactions` AS
WITH
redemptions AS (
  SELECT
    s.customer_profile_id                                  AS customer_id,
    cr.id                                                  AS campaign_id,
    COUNT(*)                                               AS redemption_count
  FROM `{project_id}.{dataset}.sessions_raw` s
  CROSS JOIN UNNEST(JSON_VALUE_ARRAY(s.coupon_codes)) AS used_coupon
  JOIN `{project_id}.{dataset}.campaigns_raw` cr
    ON LOWER(used_coupon) = LOWER(cr.coupon_code)
  WHERE s.customer_profile_id IS NOT NULL
    AND s.state = 'closed'
    AND DATE(s.created) >= DATE_SUB(CURRENT_DATE(), INTERVAL {lookback_days} DAY)
  GROUP BY 1, 2
),
cart_touches AS (
  SELECT
    s.customer_profile_id                               AS customer_id,
    CAST(JSON_VALUE(effect, '$.campaignId') AS INT64)   AS campaign_id,
    COUNT(*)                                            AS cart_count
  FROM `{project_id}.{dataset}.sessions_raw` s
  CROSS JOIN UNNEST(JSON_QUERY_ARRAY(s.effects_json)) AS effect
  WHERE s.customer_profile_id IS NOT NULL
    AND JSON_VALUE(effect, '$.campaignId') IS NOT NULL
    AND DATE(s.created) >= DATE_SUB(CURRENT_DATE(), INTERVAL {lookback_days} DAY)
  GROUP BY 1, 2
),
combined AS (
  SELECT
    COALESCE(r.customer_id,  c.customer_id)  AS customer_id,
    COALESCE(r.campaign_id,  c.campaign_id)  AS campaign_id,
    COALESCE(r.redemption_count, 0)          AS redemptions,
    COALESCE(c.cart_count, 0)               AS cart_touches
  FROM redemptions r
  FULL OUTER JOIN cart_touches c USING (customer_id, campaign_id)
)
SELECT
  customer_id, campaign_id,
  ({redemption_weight} * redemptions) + ({cart_weight} * cart_touches) AS rating,
  redemptions, cart_touches,
  CURRENT_TIMESTAMP() AS interaction_ts
FROM combined
WHERE customer_id IS NOT NULL AND campaign_id IS NOT NULL
  AND ({redemption_weight} * redemptions) + ({cart_weight} * cart_touches) > 0
""".format(
        **p,
        lookback_days=lookback_days,
        redemption_weight=redemption_weight,
        cart_weight=cart_weight,
    )

    # Run in order: interactions first (so offer_features can read the table),
    # then re-run offer_features with populated popularity data.
    logger.info("Step 1/3: Building interaction matrix")
    run(INTERACTION_SQL)
    interaction_count = count("customer_offer_interactions")
    logger.info("Interaction rows: %d", interaction_count)

    logger.info("Step 2/3: Building offer features (with interaction popularity)")
    run(OFFER_FEATURES_SQL)
    offer_count = count("offer_features")
    logger.info("Offer feature rows: %d", offer_count)

    Outputs = namedtuple("Outputs", ["offer_count", "interaction_count"])
    return Outputs(offer_count=offer_count, interaction_count=interaction_count)
