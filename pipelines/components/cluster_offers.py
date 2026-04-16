"""
KFP component: Cluster offers and compute the default offer ranking.

Step 1: Train BigQuery ML K-Means model on offer features.
Step 2: Assign each offer to its nearest cluster → offer_clusters table.
Step 3: Compute the globally-sorted default_offer_ranking table (cold-start list).
"""

from __future__ import annotations

from kfp.dsl import component, NamedTuple


@component(
    base_image="python:3.11-slim",
    packages_to_install=["google-cloud-bigquery>=3.17.0"],
)
def cluster_offers(
    project_id: str,
    dataset: str,
    model_id: str,
    num_clusters: int,
    max_iterations: int,
    early_stop: bool,
    popularity_weight: float,
    discount_weight: float,
    urgency_weight: float,
) -> NamedTuple("Outputs", [("cluster_count", int)]):
    """
    Trains offer K-Means model, assigns cluster IDs, and builds default ranking.
    Returns the number of distinct clusters produced.
    """
    import logging
    from collections import namedtuple
    from google.cloud import bigquery

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("cluster_offers")

    bq = bigquery.Client(project=project_id)
    p = {"project_id": project_id, "dataset": dataset, "model_id": model_id}

    def run(sql: str, label: str = "") -> None:
        logger.info("Running: %s", label or sql[:60])
        job = bq.query(sql)
        job.result()
        if job.errors:
            raise RuntimeError(f"BQ error [{label}]: {job.errors}")

    # ── 1. Train K-Means ──────────────────────────────────────────────────
    run("""
CREATE OR REPLACE MODEL `{project_id}.{dataset}.{model_id}`
OPTIONS (
  model_type           = 'KMEANS',
  num_clusters         = {num_clusters},
  max_iterations       = {max_iterations},
  early_stop           = {early_stop},
  STANDARDIZE_FEATURES = TRUE
)
AS
SELECT
  discount_value_norm, min_spend_norm, days_until_expiry_norm,
  historical_redemption_rate,
  is_percentage_discount, is_fixed_discount, is_free_shipping, is_bundle,
  cat_electronics, cat_clothing, cat_food, cat_home, cat_sports, cat_beauty
FROM `{project_id}.{dataset}.offer_features`
WHERE is_active = TRUE
""".format(**p, num_clusters=num_clusters, max_iterations=max_iterations,
           early_stop=str(early_stop).upper()),
    "K-Means training")

    # ── 2. Predict clusters ───────────────────────────────────────────────
    run("""
CREATE OR REPLACE TABLE `{project_id}.{dataset}.offer_clusters` AS
SELECT
  campaign_id,
  centroid_id                                              AS cluster_id,
  nearest_centroids_distance[SAFE_OFFSET(0)].DISTANCE     AS cluster_distance,
  CURRENT_TIMESTAMP()                                      AS clustered_at
FROM ML.PREDICT(
  MODEL `{project_id}.{dataset}.{model_id}`,
  (
    SELECT
      campaign_id, discount_value_norm, min_spend_norm, days_until_expiry_norm,
      historical_redemption_rate, is_percentage_discount, is_fixed_discount,
      is_free_shipping, is_bundle, cat_electronics, cat_clothing, cat_food,
      cat_home, cat_sports, cat_beauty
    FROM `{project_id}.{dataset}.offer_features`
  )
)
""".format(**p), "Cluster prediction")

    # ── 3. Default ranking ────────────────────────────────────────────────
    run("""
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
max_vals AS (SELECT MAX(total_weight) AS max_weight FROM popularity)
SELECT
  of.campaign_id, of.campaign_name, of.discount_type, of.discount_value,
  of.min_spend, of.days_until_expiry, of.is_active,
  oc.cluster_id,
  COALESCE(p.total_weight, 0.0)   AS popularity_weight_raw,
  COALESCE(p.unique_customers, 0) AS unique_customers,
  COALESCE(p.total_redemptions, 0) AS total_redemptions,
  ROUND(
      {popularity_weight} * SAFE_DIVIDE(COALESCE(p.total_weight, 0.0), NULLIF(mv.max_weight, 0))
    + {discount_weight}   * COALESCE(of.discount_value_norm, 0.0)
    + {urgency_weight}    * (1.0 - LEAST(COALESCE(of.days_until_expiry_norm, 0.0), 1.0)),
    6
  ) AS default_score,
  ROW_NUMBER() OVER (ORDER BY
      {popularity_weight} * SAFE_DIVIDE(COALESCE(p.total_weight, 0.0), NULLIF(mv.max_weight, 0))
    + {discount_weight}   * COALESCE(of.discount_value_norm, 0.0)
    + {urgency_weight}    * (1.0 - LEAST(COALESCE(of.days_until_expiry_norm, 0.0), 1.0))
    DESC
  ) AS rank,
  CURRENT_TIMESTAMP() AS computed_at
FROM `{project_id}.{dataset}.offer_features` of
LEFT JOIN `{project_id}.{dataset}.offer_clusters`  oc USING (campaign_id)
LEFT JOIN popularity                                p  USING (campaign_id)
CROSS JOIN max_vals mv
WHERE of.is_active = TRUE
ORDER BY rank ASC
""".format(**p,
           popularity_weight=popularity_weight,
           discount_weight=discount_weight,
           urgency_weight=urgency_weight),
    "Default ranking")

    # ── Return cluster count ──────────────────────────────────────────────
    rows = list(bq.query(f"""
        SELECT COUNT(DISTINCT cluster_id) AS n
        FROM `{project_id}.{dataset}.offer_clusters`
    """).result())
    cluster_count = rows[0].n
    logger.info("Produced %d offer clusters", cluster_count)

    Outputs = namedtuple("Outputs", ["cluster_count"])
    return Outputs(cluster_count=cluster_count)
