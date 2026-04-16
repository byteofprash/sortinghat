"""
NBOPredictor — orchestrates real-time offer recommendations.

Routing logic:
  Customer has interaction history?
    YES → BQ ML ML.PREDICT (personalised, MF model)       source="model"
    NO  → pre-computed default_offer_ranking table         source="default_ranking"

The default_ranking is the SAME sorted list for every cold-start customer —
curated by a composite score (popularity + discount attractiveness + urgency).
Both code paths return offers in the same schema so callers are unaffected.

In-process caches (TTL-based) keep BQ round-trips minimal for high-traffic
cold-start scenarios.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Literal

from google.cloud import bigquery

from src.models.recommender import MatrixFactorizationRecommender

logger = logging.getLogger(__name__)

# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class OfferScore:
    campaign_id: int
    campaign_name: str
    score: float
    cluster_id: int | None
    discount_type: str
    discount_value: float
    min_spend: float
    days_until_expiry: int | None
    # Category membership flags
    cat_electronics: int = 0
    cat_clothing: int = 0
    cat_food: int = 0
    cat_home: int = 0
    cat_sports: int = 0
    cat_beauty: int = 0


@dataclass
class RecommendationResponse:
    customer_id: str
    offers: list[OfferScore]
    source: Literal["model", "default_ranking"]
    latency_ms: float


# ── Simple TTL cache ──────────────────────────────────────────────────────────

@dataclass
class _CacheEntry:
    value: object
    expires_at: float


class _TTLCache:
    def __init__(self, ttl_seconds: float) -> None:
        self._ttl = ttl_seconds
        self._store: dict[str, _CacheEntry] = {}

    def get(self, key: str) -> object | None:
        entry = self._store.get(key)
        if entry and time.monotonic() < entry.expires_at:
            return entry.value
        return None

    def set(self, key: str, value: object) -> None:
        self._store[key] = _CacheEntry(
            value=value, expires_at=time.monotonic() + self._ttl
        )


# ── SQL for default ranking ───────────────────────────────────────────────────

_DEFAULT_RANKING_SQL = """
SELECT
  campaign_id,
  campaign_name,
  cluster_id,
  discount_type,
  discount_value,
  min_spend,
  days_until_expiry,
  default_score               AS score,
  cat_electronics,
  cat_clothing,
  cat_food,
  cat_home,
  cat_sports,
  cat_beauty
FROM `{project_id}.{dataset}.default_offer_ranking`
JOIN `{project_id}.{dataset}.offer_features` USING (campaign_id)
ORDER BY rank ASC
LIMIT {top_n}
"""

_CUSTOMER_EXISTS_SQL = """
SELECT COUNT(1) AS n
FROM `{project_id}.{dataset}.customer_offer_interactions`
WHERE customer_id = '{customer_id}'
LIMIT 1
"""


class NBOPredictor:
    """
    Recommendation orchestrator for the serving layer.

    Args:
        bq_client:             Authenticated BigQuery client.
        recommender:           Pre-configured MatrixFactorizationRecommender.
        project_id:            GCP project.
        dataset:               BigQuery dataset name.
        default_top_n:         Default number of offers to return.
        default_ranking_ttl:   Seconds to cache the cold-start list (default 300).
        exists_check_ttl:      Seconds to cache per-customer existence checks (default 60).
    """

    def __init__(
        self,
        bq_client: bigquery.Client,
        recommender: MatrixFactorizationRecommender,
        project_id: str,
        dataset: str,
        default_top_n: int = 10,
        default_ranking_ttl: float = 300.0,
        exists_check_ttl: float = 60.0,
    ) -> None:
        self._client = bq_client
        self._recommender = recommender
        self._project_id = project_id
        self._dataset = dataset
        self._default_top_n = default_top_n

        # Cache the default ranking list (same for every cold-start customer)
        self._default_cache = _TTLCache(default_ranking_ttl)
        # Cache per-customer "has history" checks to avoid a BQ call per request
        self._exists_cache = _TTLCache(exists_check_ttl)

    # ── Public API ────────────────────────────────────────────────────────────

    def recommend(
        self,
        customer_id: str,
        top_n: int | None = None,
    ) -> RecommendationResponse:
        """
        Return ranked offers for `customer_id`.

        Routing:
          - Customer exists in interactions table → personalised MF scoring
          - Otherwise                             → pre-computed default ranking
        """
        n = top_n or self._default_top_n
        t0 = time.monotonic()

        if self._customer_has_history(customer_id):
            offers = self._score_via_mf(customer_id, n)
            source: Literal["model", "default_ranking"] = "model"
        else:
            offers = self._default_ranking(n)
            source = "default_ranking"

        latency_ms = (time.monotonic() - t0) * 1000
        logger.info(
            "recommend customer=%s source=%s offers=%d latency_ms=%.1f",
            customer_id, source, len(offers), latency_ms,
        )
        return RecommendationResponse(
            customer_id=customer_id,
            offers=offers,
            source=source,
            latency_ms=latency_ms,
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _customer_has_history(self, customer_id: str) -> bool:
        cached = self._exists_cache.get(customer_id)
        if cached is not None:
            return bool(cached)

        sql = _CUSTOMER_EXISTS_SQL.format(
            project_id=self._project_id,
            dataset=self._dataset,
            customer_id=customer_id,
        )
        rows = list(self._client.query(sql).result())
        exists = bool(rows and rows[0].n > 0)
        self._exists_cache.set(customer_id, exists)
        return exists

    def _score_via_mf(self, customer_id: str, top_n: int) -> list[OfferScore]:
        rows = self._recommender.get_recommendations(customer_id, top_n)
        return [self._row_to_offer_score(r) for r in rows]

    def _default_ranking(self, top_n: int) -> list[OfferScore]:
        """
        Return the pre-computed globally-sorted offer list.
        Same list for every cold-start customer.
        Cached in-process for `default_ranking_ttl` seconds.
        """
        cache_key = f"default:{top_n}"
        cached = self._default_cache.get(cache_key)
        if cached is not None:
            return list(cached)  # return a copy

        sql = _DEFAULT_RANKING_SQL.format(
            project_id=self._project_id,
            dataset=self._dataset,
            top_n=top_n,
        )
        rows = list(self._client.query(sql).result())
        offers = [self._row_to_offer_score(dict(r)) for r in rows]
        self._default_cache.set(cache_key, offers)
        return offers

    @staticmethod
    def _row_to_offer_score(row: dict) -> OfferScore:
        return OfferScore(
            campaign_id=int(row["campaign_id"]),
            campaign_name=str(row.get("campaign_name", "")),
            score=float(row.get("score") or row.get("predicted_rating_implicit") or 0.0),
            cluster_id=int(row["cluster_id"]) if row.get("cluster_id") is not None else None,
            discount_type=str(row.get("discount_type", "")),
            discount_value=float(row.get("discount_value") or 0.0),
            min_spend=float(row.get("min_spend") or 0.0),
            days_until_expiry=(
                int(row["days_until_expiry"]) if row.get("days_until_expiry") is not None else None
            ),
            cat_electronics=int(row.get("cat_electronics") or 0),
            cat_clothing=int(row.get("cat_clothing") or 0),
            cat_food=int(row.get("cat_food") or 0),
            cat_home=int(row.get("cat_home") or 0),
            cat_sports=int(row.get("cat_sports") or 0),
            cat_beauty=int(row.get("cat_beauty") or 0),
        )
