"""
Smoke tests and demo for the Sortinghat NBO recommendation system.

Tests both the Python layer (NBOPredictor directly) and the HTTP API.

Usage:
  # Test predictor directly (requires GCP credentials):
  python scripts/test_recommendations.py --customer-id CUST_123

  # Test HTTP API (requires running API server):
  python scripts/test_recommendations.py --api-url http://localhost:8080 --customer-id CUST_123

  # Run all assertions (exits with code 1 on failure):
  python scripts/test_recommendations.py --customer-id CUST_123 --assert
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sortinghat NBO smoke tests")
    p.add_argument("--customer-id",  default="TEST_CUSTOMER_001",
                   help="A known customer ID with interaction history")
    p.add_argument("--top-n",        type=int, default=5)
    p.add_argument("--api-url",      default=None,
                   help="If provided, test the HTTP API instead of the predictor directly")
    p.add_argument("--assert",       dest="do_assert", action="store_true",
                   help="Raise AssertionError / exit 1 on any failure")
    return p.parse_args()


# ── Predictor-level tests ──────────────────────────────────────────────────────

def test_known_customer(predictor, customer_id: str, top_n: int, do_assert: bool):
    print(f"\n[1] Known customer: {customer_id!r}")
    t0 = time.monotonic()
    result = predictor.recommend(customer_id, top_n)
    elapsed = (time.monotonic() - t0) * 1000

    print(f"    source      : {result.source}")
    print(f"    offers      : {len(result.offers)}")
    print(f"    latency_ms  : {elapsed:.1f}")
    for o in result.offers:
        print(f"      [{o.campaign_id:>4}] score={o.score:.4f}  "
              f"cluster={o.cluster_id}  {o.campaign_name!r}")

    if do_assert:
        assert result.source == "model", \
            f"Expected source='model', got {result.source!r}"
        assert len(result.offers) == top_n, \
            f"Expected {top_n} offers, got {len(result.offers)}"
        assert all(o.campaign_id > 0 for o in result.offers), "Invalid campaign_id"
        assert all(o.cluster_id is not None for o in result.offers), "Missing cluster_id"
    print("    PASS")


def test_cold_start(predictor, top_n: int, do_assert: bool):
    fake_id = "__NONEXISTENT_CUSTOMER_XYZ__"
    print(f"\n[2] Cold-start customer: {fake_id!r}")
    result1 = predictor.recommend(fake_id, top_n)
    result2 = predictor.recommend(fake_id, top_n)  # second call should return same list

    print(f"    source      : {result1.source}")
    print(f"    offers      : {len(result1.offers)}")
    for o in result1.offers:
        print(f"      [{o.campaign_id:>4}] score={o.score:.4f}  "
              f"cluster={o.cluster_id}  {o.campaign_name!r}")

    if do_assert:
        assert result1.source == "default_ranking", \
            f"Expected source='default_ranking', got {result1.source!r}"
        assert len(result1.offers) == top_n, \
            f"Expected {top_n} offers, got {len(result1.offers)}"
        # Same list for two different cold-start calls
        ids1 = [o.campaign_id for o in result1.offers]
        ids2 = [o.campaign_id for o in result2.offers]
        assert ids1 == ids2, \
            f"Cold-start list is not stable: {ids1} vs {ids2}"
    print("    PASS")


def test_two_cold_start_customers_identical(predictor, top_n: int, do_assert: bool):
    print(f"\n[3] Two cold-start customers should get identical ranked lists")
    r1 = predictor.recommend("__COLD_A__", top_n)
    r2 = predictor.recommend("__COLD_B__", top_n)

    ids1 = [o.campaign_id for o in r1.offers]
    ids2 = [o.campaign_id for o in r2.offers]
    print(f"    customer A offers: {ids1}")
    print(f"    customer B offers: {ids2}")

    if do_assert:
        assert ids1 == ids2, \
            f"Cold-start lists differ between customers: {ids1} vs {ids2}"
    print("    PASS")


# ── API-level tests ────────────────────────────────────────────────────────────

def test_api(api_url: str, customer_id: str, top_n: int, do_assert: bool):
    import urllib.request

    def post(path: str, body: dict | None = None) -> dict:
        url = f"{api_url.rstrip('/')}{path}"
        if body:
            data = json.dumps(body).encode()
            req = urllib.request.Request(url, data=data,
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
        else:
            req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())

    print(f"\n[API-1] GET /health")
    health = post("/health")
    print(f"    status: {health.get('status')}")
    if do_assert:
        assert health.get("status") == "ok"
    print("    PASS")

    print(f"\n[API-2] POST /recommend  customer={customer_id!r}")
    result = post("/recommend", {"customer_id": customer_id, "top_n": top_n})
    print(f"    source     : {result.get('source')}")
    print(f"    offers     : {len(result.get('offers', []))}")
    print(f"    latency_ms : {result.get('latency_ms')}")
    if do_assert:
        assert "offers" in result
        assert isinstance(result["offers"], list)
    print("    PASS")

    print(f"\n[API-3] POST /recommend  cold-start")
    cold = post("/recommend", {"customer_id": "__COLD_API__", "top_n": top_n})
    print(f"    source: {cold.get('source')}")
    if do_assert:
        assert cold.get("source") == "default_ranking"
    print("    PASS")

    print(f"\n[API-4] GET /offers/active")
    offers = post("/offers/active")
    print(f"    active offers: {len(offers)}")
    if do_assert:
        assert isinstance(offers, list)
        assert len(offers) > 0, "No active offers returned"
    print("    PASS")


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if args.api_url:
        test_api(args.api_url, args.customer_id, args.top_n, args.do_assert)
        return

    # Direct predictor tests (requires GCP credentials)
    from google.cloud import bigquery
    from src.config import get_settings, load_yaml_config
    from src.models.recommender import MatrixFactorizationRecommender
    from src.serving.predictor import NBOPredictor

    settings = get_settings()
    cfg = load_yaml_config()
    mf_cfg = cfg["models"]["matrix_factorization"]

    bq_client = bigquery.Client(project=settings.gcp_project_id)

    sql_path = Path(__file__).parent.parent / "sql" / "recommendations.sql"
    recommender = MatrixFactorizationRecommender(
        bq_client=bq_client,
        project_id=settings.gcp_project_id,
        dataset=settings.gcp_bq_dataset,
        model_id=mf_cfg["model_id"],
        num_factors=mf_cfg["num_factors"],
        num_iterations=mf_cfg["num_iterations"],
        l2_reg=mf_cfg["l2_reg"],
        wals_alpha=mf_cfg["wals_alpha"],
        sql_template_path=sql_path if sql_path.exists() else None,
    )

    predictor = NBOPredictor(
        bq_client=bq_client,
        recommender=recommender,
        project_id=settings.gcp_project_id,
        dataset=settings.gcp_bq_dataset,
        default_top_n=args.top_n,
    )

    try:
        test_known_customer(predictor, args.customer_id, args.top_n, args.do_assert)
        test_cold_start(predictor, args.top_n, args.do_assert)
        test_two_cold_start_customers_identical(predictor, args.top_n, args.do_assert)
        print("\nAll tests passed.")
    except (AssertionError, Exception) as exc:
        print(f"\nFAIL: {exc}")
        if args.do_assert:
            sys.exit(1)


if __name__ == "__main__":
    main()
