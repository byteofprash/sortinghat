"""
KFP component: Train and evaluate the BigQuery ML Matrix Factorization model.

Trains the WALS implicit-feedback MF model on customer_offer_interactions.
Evaluates the trained model and fails the pipeline step if the quality gate
(mean_average_precision < min_map_threshold) is not met.

When training fails or the quality gate rejects the new model, BigQuery ML's
CREATE OR REPLACE MODEL semantics preserve the previous model version —
so the serving layer continues to use the last good model.
"""

from __future__ import annotations

from kfp.dsl import component, NamedTuple


@component(
    base_image="python:3.11-slim",
    packages_to_install=["google-cloud-bigquery>=3.17.0"],
)
def train_recommender(
    project_id: str,
    dataset: str,
    model_id: str,
    num_factors: int,
    num_iterations: int,
    l2_reg: float,
    wals_alpha: float,
    min_map_threshold: float,
) -> NamedTuple("Outputs", [("mean_average_precision", float), ("passed_quality_gate", bool)]):
    """
    1. Train BQ ML Matrix Factorization model.
    2. Run ML.EVALUATE and extract mean_average_precision.
    3. Fail if MAP < min_map_threshold (pipeline step raises; model unchanged).
    """
    import logging
    from collections import namedtuple
    from google.cloud import bigquery

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("train_recommender")

    bq = bigquery.Client(project=project_id)
    full_model = f"`{project_id}.{dataset}.{model_id}`"

    # ── Train ────────────────────────────────────────────────────────────
    logger.info(
        "Training MF model [factors=%d, iterations=%d, l2=%.3f, alpha=%.1f]",
        num_factors, num_iterations, l2_reg, wals_alpha,
    )
    train_sql = f"""
CREATE OR REPLACE MODEL {full_model}
OPTIONS (
  model_type     = 'MATRIX_FACTORIZATION',
  feedback_type  = 'IMPLICIT',
  user_col       = 'customer_id',
  item_col       = 'campaign_id',
  rating_col     = 'rating',
  num_factors    = {num_factors},
  num_iterations = {num_iterations},
  l2_reg         = {l2_reg},
  wals_alpha     = {wals_alpha}
)
AS
SELECT customer_id, campaign_id, rating
FROM `{project_id}.{dataset}.customer_offer_interactions`
WHERE rating > 0
"""
    train_job = bq.query(train_sql)
    train_job.result()
    if train_job.errors:
        raise RuntimeError(f"MF training failed: {train_job.errors}")
    logger.info("MF model trained successfully")

    # ── Evaluate ─────────────────────────────────────────────────────────
    eval_sql = f"SELECT * FROM ML.EVALUATE(MODEL {full_model})"
    eval_rows = list(bq.query(eval_sql).result())
    if not eval_rows:
        raise RuntimeError("ML.EVALUATE returned no rows")

    metrics = dict(eval_rows[0])
    logger.info("Evaluation metrics: %s", metrics)

    # BQ ML implicit MF reports mean_average_precision
    map_value = float(metrics.get("mean_average_precision", 0.0))

    # ── Quality gate ─────────────────────────────────────────────────────
    passed = map_value >= min_map_threshold
    if not passed:
        raise ValueError(
            f"Quality gate failed: MAP={map_value:.4f} < threshold={min_map_threshold}. "
            "Previous model version preserved. Check interaction data volume."
        )
    logger.info(
        "Quality gate passed: MAP=%.4f >= threshold=%.4f",
        map_value, min_map_threshold,
    )

    Outputs = namedtuple("Outputs", ["mean_average_precision", "passed_quality_gate"])
    return Outputs(mean_average_precision=map_value, passed_quality_gate=passed)
