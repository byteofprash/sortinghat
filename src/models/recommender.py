"""
Personalised offer recommender via BigQuery ML Matrix Factorization.

Uses the WALS (Weighted Alternating Least Squares) algorithm with implicit
feedback — the standard approach when we have engagement signals (redemptions,
cart touches) rather than explicit star ratings.

The customer × campaign interaction matrix is built by interaction_matrix.sql:
  rating = (3.0 × redemption_count) + (1.0 × cart_session_count)

At serve time, ML.PREDICT scores all active offers for a single customer by
evaluating the learned latent factor dot-products.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from google.cloud import bigquery

logger = logging.getLogger(__name__)

# ── SQL templates ─────────────────────────────────────────────────────────────

_CREATE_MODEL_SQL = """
CREATE OR REPLACE MODEL `{project_id}.{dataset}.{model_id}`
OPTIONS (
  model_type     = 'MATRIX_FACTORIZATION',
  feedback_type  = 'IMPLICIT',
  user_col       = 'customer_id',
  item_col       = 'campaign_id',
  rating_col     = 'rating',
  -- num_factors: dimensionality of the latent space.
  -- 16 is appropriate for ~100 items; larger values can overfit with sparse data.
  num_factors    = {num_factors},
  num_iterations = {num_iterations},
  l2_reg         = {l2_reg},
  -- wals_alpha: confidence scaling factor. A value of 40 is the standard
  -- recommendation from the original WALS paper (Hu et al., 2008).
  wals_alpha     = {wals_alpha}
)
AS
SELECT
  customer_id,
  campaign_id,
  rating
FROM `{project_id}.{dataset}.customer_offer_interactions`
WHERE rating > 0
"""

_EVALUATE_SQL = """
SELECT *
FROM ML.EVALUATE(MODEL `{project_id}.{dataset}.{model_id}`)
"""

_CUSTOMER_EXISTS_SQL = """
SELECT COUNT(1) AS n
FROM `{project_id}.{dataset}.customer_offer_interactions`
WHERE customer_id = '{customer_id}'
LIMIT 1
"""

# Inline serving query — the file-based version is in sql/recommendations.sql.
# This string is used when the SQL file path is not provided.
_RECOMMEND_SQL = """
SELECT
  pred.campaign_id,
  pred.predicted_rating_implicit   AS score,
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
    SELECT
      '{customer_id}' AS customer_id,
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
"""

# Regex that matches only safe customer ID characters (alphanumeric + _-@.)
_SAFE_CUSTOMER_ID_RE = re.compile(r"^[\w\-@.]+$")


class MatrixFactorizationRecommender:
    """
    Manages the BigQuery ML Matrix Factorization model.

    Training runs inside BigQuery (no local GPU/CPU compute needed).
    Serving is a single ML.PREDICT query per customer request.
    """

    def __init__(
        self,
        bq_client: bigquery.Client,
        project_id: str,
        dataset: str,
        model_id: str = "sortinghat_mf_model",
        num_factors: int = 16,
        num_iterations: int = 20,
        l2_reg: float = 0.1,
        wals_alpha: float = 40.0,
        sql_template_path: str | Path | None = None,
    ) -> None:
        self.client = bq_client
        self._params = {
            "project_id": project_id,
            "dataset": dataset,
            "model_id": model_id,
            "num_factors": num_factors,
            "num_iterations": num_iterations,
            "l2_reg": l2_reg,
            "wals_alpha": wals_alpha,
        }
        self._sql_template: str | None = None
        if sql_template_path:
            self._sql_template = Path(sql_template_path).read_text()

    def _run(self, sql: str) -> bigquery.QueryJob:
        job = self.client.query(sql)
        job.result()
        if job.errors:
            raise RuntimeError(f"BQ job failed: {job.errors}")
        return job

    def train(self) -> bigquery.QueryJob:
        """
        Train (or retrain) the Matrix Factorization model.

        BQ ML replaces the previous model only on success — if training fails
        (e.g. insufficient data), the prior model version is preserved and
        the pipeline step raises an exception.
        """
        logger.info(
            "Training MF model [factors=%d, iterations=%d, l2=%.3f, alpha=%.1f]",
            self._params["num_factors"],
            self._params["num_iterations"],
            self._params["l2_reg"],
            self._params["wals_alpha"],
        )
        job = self._run(_CREATE_MODEL_SQL.format(**self._params))
        logger.info("MF model trained successfully")
        return job

    def evaluate(self) -> dict[str, float]:
        """
        Run ML.EVALUATE on the trained model.

        For IMPLICIT feedback MF, BQ ML reports:
          mean_average_precision, mean_squared_error (reconstruction).

        Returns a dict of metric_name → value.
        Raises RuntimeError if the model does not exist yet.
        """
        sql = _EVALUATE_SQL.format(**self._params)
        rows = list(self.client.query(sql).result())
        if not rows:
            raise RuntimeError("ML.EVALUATE returned no rows — model may not exist.")
        metrics = dict(rows[0])
        logger.info("MF model evaluation: %s", metrics)
        return metrics

    def get_recommendations(
        self,
        customer_id: str,
        top_n: int = 10,
    ) -> list[dict]:
        """
        Score all active offers for `customer_id` and return the top-N.

        Security: customer_id is validated against a strict allowlist regex
        before interpolation into the SQL string (BQ ML.PREDICT does not
        support parameterised user IDs).

        Returns a list of dicts with keys:
          campaign_id, score, campaign_name, discount_type, discount_value,
          min_spend, days_until_expiry, cluster_id, cat_* flags.
        """
        if not _SAFE_CUSTOMER_ID_RE.match(customer_id):
            raise ValueError(
                f"customer_id contains unsafe characters: {customer_id!r}"
            )

        template = self._sql_template or _RECOMMEND_SQL
        sql = template.format(
            **self._params,
            customer_id=customer_id,
            top_n=top_n,
        )
        rows = list(self.client.query(sql).result())
        return [dict(row) for row in rows]

    def customer_has_history(self, customer_id: str) -> bool:
        """
        Return True if the customer has at least one interaction row.
        Used by NBOPredictor to decide between model and default_ranking.
        """
        if not _SAFE_CUSTOMER_ID_RE.match(customer_id):
            raise ValueError(
                f"customer_id contains unsafe characters: {customer_id!r}"
            )
        sql = _CUSTOMER_EXISTS_SQL.format(**self._params, customer_id=customer_id)
        result = list(self.client.query(sql).result())
        return bool(result and result[0].n > 0)
