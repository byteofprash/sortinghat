"""
Offer clustering via BigQuery ML K-Means.

Clusters the ~100 Talon.one campaigns by their feature attributes
(discount type, value, minimum spend, category tags, historical redemption rate).

This is the first stage of the recommendation pipeline:
  - Understand offer diversity (what "kinds" of offers exist)
  - Power the composite score in default_ranking.sql (cluster_id is a feature)
  - Enable future cluster-level analytics and A/B experiments
"""

from __future__ import annotations

import logging

from google.cloud import bigquery

logger = logging.getLogger(__name__)

# ── SQL templates ─────────────────────────────────────────────────────────────
# Placeholders use {key} format; substituted via .format(**params)

_CREATE_MODEL_SQL = """
CREATE OR REPLACE MODEL `{project_id}.{dataset}.{model_id}`
OPTIONS (
  model_type           = 'KMEANS',
  num_clusters         = {num_clusters},
  max_iterations       = {max_iterations},
  early_stop           = {early_stop},
  -- Standardise so that binary category flags (0/1) and continuous normalised
  -- floats (0.0–1.0) have equal influence on cluster distances.
  STANDARDIZE_FEATURES = TRUE
)
AS
SELECT
  -- Continuous normalised features (already in [0,1] from offer_features.sql)
  discount_value_norm,
  min_spend_norm,
  days_until_expiry_norm,
  historical_redemption_rate,
  -- Discount type one-hot
  is_percentage_discount,
  is_fixed_discount,
  is_free_shipping,
  is_bundle,
  -- Category membership
  cat_electronics,
  cat_clothing,
  cat_food,
  cat_home,
  cat_sports,
  cat_beauty
FROM `{project_id}.{dataset}.offer_features`
WHERE is_active = TRUE
"""

_PREDICT_CLUSTERS_SQL = """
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
      campaign_id,
      discount_value_norm,
      min_spend_norm,
      days_until_expiry_norm,
      historical_redemption_rate,
      is_percentage_discount,
      is_fixed_discount,
      is_free_shipping,
      is_bundle,
      cat_electronics,
      cat_clothing,
      cat_food,
      cat_home,
      cat_sports,
      cat_beauty
    FROM `{project_id}.{dataset}.offer_features`
    -- All offers (active and inactive) so analytics can view full cluster map
  )
)
"""

_CENTROIDS_SQL = """
SELECT *
FROM ML.CENTROIDS(MODEL `{project_id}.{dataset}.{model_id}`)
ORDER BY centroid_id, feature_name
"""

_CLUSTER_STATS_SQL = """
SELECT cluster_id, COUNT(*) AS offer_count
FROM `{project_id}.{dataset}.offer_clusters`
GROUP BY cluster_id
ORDER BY cluster_id
"""


class OfferClusteringModel:
    """
    Manages the BigQuery ML K-Means model for offer clustering.

    All heavy computation runs inside BigQuery — this class is a thin
    Python orchestrator that submits BQ jobs and reads results.
    """

    def __init__(
        self,
        bq_client: bigquery.Client,
        project_id: str,
        dataset: str,
        model_id: str = "sortinghat_offer_clusters",
        num_clusters: int = 8,
        max_iterations: int = 50,
        early_stop: bool = True,
    ) -> None:
        self.client = bq_client
        self.project_id = project_id
        self.dataset = dataset
        self._params = {
            "project_id": project_id,
            "dataset": dataset,
            "model_id": model_id,
            "num_clusters": num_clusters,
            "max_iterations": max_iterations,
            "early_stop": str(early_stop).upper(),  # BQ SQL: TRUE / FALSE
        }

    def _run(self, sql: str) -> bigquery.QueryJob:
        job = self.client.query(sql)
        job.result()
        if job.errors:
            raise RuntimeError(f"BQ job failed: {job.errors}")
        return job

    def train(self) -> bigquery.QueryJob:
        """
        Train (or retrain) the K-Means model.

        CREATE OR REPLACE MODEL is idempotent — safe to call on every
        pipeline run. BQ ML replaces the previous model only on success,
        so the prior version is preserved if training fails.
        """
        logger.info(
            "Training K-Means offer clustering model [clusters=%d]",
            self._params["num_clusters"],
        )
        sql = _CREATE_MODEL_SQL.format(**self._params)
        job = self._run(sql)
        logger.info("Offer clustering model trained successfully")
        return job

    def predict_clusters(self) -> bigquery.QueryJob:
        """
        Run ML.PREDICT on all offers and write results to offer_clusters table.
        Includes inactive offers so the full campaign catalogue is clustered.
        """
        logger.info("Assigning offers to clusters → offer_clusters table")
        sql = _PREDICT_CLUSTERS_SQL.format(**self._params)
        job = self._run(sql)
        logger.info("Cluster assignments written to offer_clusters")
        return job

    def get_cluster_stats(self) -> dict[int, int]:
        """
        Return {cluster_id: offer_count} for logging and validation.
        Raises if offer_clusters table does not exist yet.
        """
        sql = _CLUSTER_STATS_SQL.format(**self._params)
        rows = list(self.client.query(sql).result())
        stats = {row.cluster_id: row.offer_count for row in rows}
        logger.info("Cluster stats: %s", stats)
        return stats

    def get_centroids(self) -> list[dict]:
        """Return the centroid feature values for each cluster (useful for labelling)."""
        sql = _CENTROIDS_SQL.format(**self._params)
        return [dict(row) for row in self.client.query(sql).result()]
