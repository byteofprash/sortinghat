"""
Vertex AI Pipeline: Sortinghat Next Best Offer.

DAG:
  ingest_data
      └── engineer_features
              ├── cluster_offers    [parallel]
              └── train_recommender [parallel, critical path]

Compile with:
  python scripts/run_pipeline.py --compile-only

Submit with:
  python scripts/run_pipeline.py --run-now
"""

from __future__ import annotations

import kfp
from kfp import dsl

from pipelines.components.ingest_data import ingest_data
from pipelines.components.engineer_features import engineer_features
from pipelines.components.cluster_offers import cluster_offers
from pipelines.components.train_recommender import train_recommender


@dsl.pipeline(
    name="sortinghat-nbo-pipeline",
    description=(
        "Daily Next Best Offer pipeline: ingest Talon.one data, "
        "cluster offers, train Matrix Factorization recommender."
    ),
)
def nbo_pipeline(
    # ── GCP ──────────────────────────────────────────────────────────────
    project_id: str = "",
    dataset: str = "sortinghat",
    bq_location: str = "US",

    # ── Talon.one ────────────────────────────────────────────────────────
    talone_base_url: str = "",
    talone_api_key: str = "",
    talone_app_id: int = 1,

    # ── Interaction signal weights ────────────────────────────────────────
    lookback_days: int = 180,
    redemption_weight: float = 3.0,
    cart_weight: float = 1.0,

    # ── Offer clustering ──────────────────────────────────────────────────
    clustering_model_id: str = "sortinghat_offer_clusters",
    num_clusters: int = 8,
    max_cluster_iterations: int = 50,
    early_stop: bool = True,

    # ── Default ranking weights ───────────────────────────────────────────
    popularity_weight: float = 0.5,
    discount_weight: float = 0.3,
    urgency_weight: float = 0.2,

    # ── Matrix factorization ──────────────────────────────────────────────
    mf_model_id: str = "sortinghat_mf_model",
    num_factors: int = 16,
    num_iterations: int = 20,
    l2_reg: float = 0.1,
    wals_alpha: float = 40.0,
    min_map_threshold: float = 0.01,
) -> None:

    # ── Step 1: Ingest ────────────────────────────────────────────────────
    ingest_task = ingest_data(
        project_id=project_id,
        dataset=dataset,
        bq_location=bq_location,
        talone_base_url=talone_base_url,
        talone_api_key=talone_api_key,
        talone_app_id=talone_app_id,
        lookback_days=lookback_days,
    )
    ingest_task.set_display_name("1. Ingest Talon.one Data")
    ingest_task.set_retry(num_retries=2, backoff_duration="30s")

    # ── Step 2: Feature engineering ───────────────────────────────────────
    features_task = engineer_features(
        project_id=project_id,
        dataset=dataset,
        redemption_weight=redemption_weight,
        cart_weight=cart_weight,
        lookback_days=lookback_days,
        campaigns_loaded=ingest_task.outputs["campaigns_loaded"],
        sessions_loaded=ingest_task.outputs["sessions_loaded"],
    )
    features_task.set_display_name("2. Engineer Features")
    features_task.after(ingest_task)

    # ── Step 3a: Cluster offers + default ranking [parallel] ──────────────
    cluster_task = cluster_offers(
        project_id=project_id,
        dataset=dataset,
        model_id=clustering_model_id,
        num_clusters=num_clusters,
        max_iterations=max_cluster_iterations,
        early_stop=early_stop,
        popularity_weight=popularity_weight,
        discount_weight=discount_weight,
        urgency_weight=urgency_weight,
    )
    cluster_task.set_display_name("3a. Cluster Offers + Default Ranking")
    cluster_task.after(features_task)

    # ── Step 3b: Train MF recommender [parallel, critical path] ──────────
    train_task = train_recommender(
        project_id=project_id,
        dataset=dataset,
        model_id=mf_model_id,
        num_factors=num_factors,
        num_iterations=num_iterations,
        l2_reg=l2_reg,
        wals_alpha=wals_alpha,
        min_map_threshold=min_map_threshold,
    )
    train_task.set_display_name("3b. Train MF Recommender")
    train_task.after(features_task)
    # Steps 3a and 3b run in parallel after features_task completes.
    # Both require offer_features and customer_offer_interactions to exist.
