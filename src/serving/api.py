"""
FastAPI serving layer for the Sortinghat NBO recommendation system.

Endpoints:
  POST /recommend          — return ranked offers for a customer
  GET  /health             — liveness check
  GET  /offers/active      — list currently active campaigns (ops/debug)

Start with:
  uvicorn src.serving.api:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from google.cloud import bigquery

from src.config import get_settings, load_yaml_config
from src.models.recommender import MatrixFactorizationRecommender
from src.serving.predictor import NBOPredictor, OfferScore

logger = logging.getLogger(__name__)

# ── Pydantic request / response models ────────────────────────────────────────

class RecommendRequest(BaseModel):
    customer_id: str = Field(..., min_length=1, max_length=256,
                              description="Talon.one customerProfileId")
    top_n: int = Field(default=10, ge=1, le=100,
                        description="Number of offers to return")


class OfferResponse(BaseModel):
    campaign_id: int
    campaign_name: str
    score: float
    cluster_id: int | None
    discount_type: str
    discount_value: float
    min_spend: float
    days_until_expiry: int | None
    categories: list[str]


class RecommendResponse(BaseModel):
    customer_id: str
    offers: list[OfferResponse]
    source: Literal["model", "default_ranking"]
    latency_ms: float
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    model_id: str
    timestamp: str


# ── App lifecycle ─────────────────────────────────────────────────────────────

_predictor: NBOPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor
    settings = get_settings()
    cfg = load_yaml_config()
    mf_cfg = cfg["models"]["matrix_factorization"]

    bq_client = bigquery.Client(project=settings.gcp_project_id)

    sql_template_path = Path(__file__).parent.parent.parent / "sql" / "recommendations.sql"

    recommender = MatrixFactorizationRecommender(
        bq_client=bq_client,
        project_id=settings.gcp_project_id,
        dataset=settings.gcp_bq_dataset,
        model_id=mf_cfg["model_id"],
        num_factors=mf_cfg["num_factors"],
        num_iterations=mf_cfg["num_iterations"],
        l2_reg=mf_cfg["l2_reg"],
        wals_alpha=mf_cfg["wals_alpha"],
        sql_template_path=sql_template_path if sql_template_path.exists() else None,
    )

    serving_cfg = cfg.get("serving", {})
    _predictor = NBOPredictor(
        bq_client=bq_client,
        recommender=recommender,
        project_id=settings.gcp_project_id,
        dataset=settings.gcp_bq_dataset,
        default_top_n=settings.serving_top_n,
        default_ranking_ttl=float(serving_cfg.get("default_ranking_cache_ttl", 300)),
        exists_check_ttl=float(serving_cfg.get("active_offers_cache_ttl", 300)),
    )
    logger.info("NBOPredictor initialised [project=%s dataset=%s]",
                settings.gcp_project_id, settings.gcp_bq_dataset)
    yield
    # Cleanup (nothing to tear down for stateless BQ client)


app = FastAPI(
    title="Sortinghat NBO API",
    description="Next Best Offer recommendation service powered by BigQuery ML",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/recommend", response_model=RecommendResponse)
async def recommend(req: RecommendRequest):
    """
    Return the top-N ranked offers for a customer.

    - Customers with purchase/redemption history receive personalised rankings
      from the BigQuery ML Matrix Factorization model.
    - New customers (no history) receive the pre-computed default ranking —
      a globally sorted list based on popularity, discount attractiveness,
      and offer urgency. This list is the same for all new customers.
    """
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Predictor not initialised")

    try:
        result = _predictor.recommend(req.customer_id, req.top_n)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Recommendation failed for customer %s", req.customer_id)
        raise HTTPException(status_code=500, detail="Recommendation error") from exc

    return RecommendResponse(
        customer_id=result.customer_id,
        offers=[_offer_score_to_response(o) for o in result.offers],
        source=result.source,
        latency_ms=round(result.latency_ms, 2),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Liveness check. Returns 200 when the service is ready."""
    settings = get_settings()
    cfg = load_yaml_config()
    return HealthResponse(
        status="ok",
        model_id=cfg["models"]["matrix_factorization"]["model_id"],
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/offers/active")
async def list_active_offers(
    limit: int = Query(default=100, ge=1, le=200, description="Max offers to return"),
):
    """
    Return the list of currently active offers from BigQuery.
    Useful for ops, debugging, and campaign monitoring.
    """
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Predictor not initialised")

    settings = get_settings()
    sql = f"""
    SELECT campaign_id, campaign_name, discount_type, discount_value,
           min_spend, days_until_expiry, cluster_id, is_active
    FROM `{settings.gcp_project_id}.{settings.gcp_bq_dataset}.offer_features`
    LEFT JOIN `{settings.gcp_project_id}.{settings.gcp_bq_dataset}.offer_clusters`
      USING (campaign_id)
    WHERE is_active = TRUE
    ORDER BY campaign_id
    LIMIT {limit}
    """
    bq_client = bigquery.Client(project=settings.gcp_project_id)
    rows = list(bq_client.query(sql).result())
    return [dict(r) for r in rows]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _offer_score_to_response(offer: OfferScore) -> OfferResponse:
    categories = [
        cat for cat, flag in [
            ("electronics", offer.cat_electronics),
            ("clothing",    offer.cat_clothing),
            ("food",        offer.cat_food),
            ("home",        offer.cat_home),
            ("sports",      offer.cat_sports),
            ("beauty",      offer.cat_beauty),
        ]
        if flag
    ]
    return OfferResponse(
        campaign_id=offer.campaign_id,
        campaign_name=offer.campaign_name,
        score=round(offer.score, 6),
        cluster_id=offer.cluster_id,
        discount_type=offer.discount_type,
        discount_value=offer.discount_value,
        min_spend=offer.min_spend,
        days_until_expiry=offer.days_until_expiry,
        categories=categories,
    )
