"""
KFP component: Ingest Talon.one data into BigQuery.

Fetches campaigns and sessions from the Talon.one Management API
and writes them to campaigns_raw and sessions_raw in BigQuery.

This component is self-contained: all imports and SQL are embedded
so it runs inside an isolated KFP container without access to the repo.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from kfp.dsl import component, Output, Dataset


@component(
    base_image="python:3.11-slim",
    packages_to_install=[
        "google-cloud-bigquery>=3.17.0",
        "requests>=2.31.0",
    ],
)
def ingest_data(
    project_id: str,
    dataset: str,
    bq_location: str,
    talone_base_url: str,
    talone_api_key: str,
    talone_app_id: int,
    lookback_days: int,
    campaigns_loaded: Output[Dataset],
    sessions_loaded: Output[Dataset],
) -> None:
    """
    1. Pull all active campaigns from Talon.one → campaigns_raw (WRITE_TRUNCATE)
    2. Pull all closed sessions in the lookback window → sessions_raw (WRITE_TRUNCATE)
    """
    import json
    import logging
    import time
    from datetime import datetime as dt, timezone as tz, timedelta as td

    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    from google.cloud import bigquery

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("ingest_data")

    # ── Talon.one client (inline) ──────────────────────────────────────────
    session = requests.Session()
    session.headers.update({
        "Authorization": f"ApiKey-v1 {talone_api_key}",
        "Content-Type": "application/json",
    })
    retry = Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://",  HTTPAdapter(max_retries=retry))
    base_url = talone_base_url.rstrip("/")

    def _paginate(path, params):
        skip = 0
        while True:
            params["skip"] = skip
            r = session.get(f"{base_url}/v1/{path}", params=params, timeout=30)
            r.raise_for_status()
            data = r.json()
            items = data.get("data", [])
            if not items:
                break
            yield from items
            skip += len(items)
            if skip >= data.get("totalResultSize", 0):
                break
            time.sleep(0.1)

    # ── BigQuery setup ─────────────────────────────────────────────────────
    bq = bigquery.Client(project=project_id)
    ds_ref = bigquery.Dataset(f"{project_id}.{dataset}")
    ds_ref.location = bq_location
    bq.create_dataset(ds_ref, exists_ok=True)

    now_utc = dt.now(tz.utc)
    since = now_utc - td(days=lookback_days)

    # ── Helper schemas ────────────────────────────────────────────────────
    campaigns_schema = [
        bigquery.SchemaField("id",               "INTEGER"),
        bigquery.SchemaField("name",             "STRING"),
        bigquery.SchemaField("state",            "STRING"),
        bigquery.SchemaField("start_time",       "STRING"),
        bigquery.SchemaField("end_time",         "STRING"),
        bigquery.SchemaField("budget_json",      "STRING"),
        bigquery.SchemaField("attributes_json",  "STRING"),
        bigquery.SchemaField("tags_json",        "STRING"),
        bigquery.SchemaField("coupon_code",      "STRING"),
        bigquery.SchemaField("loaded_at",        "TIMESTAMP"),
    ]
    sessions_schema = [
        bigquery.SchemaField("id",                    "STRING"),
        bigquery.SchemaField("customer_profile_id",   "STRING"),
        bigquery.SchemaField("total",                 "FLOAT64"),
        bigquery.SchemaField("coupon_codes",          "STRING"),
        bigquery.SchemaField("effects_json",          "STRING"),
        bigquery.SchemaField("cart_item_categories",  "STRING"),
        bigquery.SchemaField("created",               "TIMESTAMP"),
        bigquery.SchemaField("state",                 "STRING"),
        bigquery.SchemaField("loaded_at",             "TIMESTAMP"),
    ]

    def _load(rows, table_name, schema, truncate=True):
        cfg = bigquery.LoadJobConfig(
            schema=schema,
            write_disposition=(
                bigquery.WriteDisposition.WRITE_TRUNCATE
                if truncate else bigquery.WriteDisposition.WRITE_APPEND
            ),
        )
        job = bq.load_table_from_json(rows, f"{project_id}.{dataset}.{table_name}", job_config=cfg)
        job.result()

    # ── Campaigns ─────────────────────────────────────────────────────────
    campaigns_raw = list(_paginate(
        f"applications/{talone_app_id}/campaigns",
        {"state": "enabled", "pageSize": 1000},
    ))
    loaded_at = now_utc.isoformat()
    campaign_rows = []
    for c in campaigns_raw:
        budget = c.get("budget") or {}
        campaign_rows.append({
            "id":              c["id"],
            "name":            c.get("name", ""),
            "state":           c.get("state", ""),
            "start_time":      c.get("startTime"),
            "end_time":        c.get("endTime"),
            "budget_json":     json.dumps({"total": budget.get("total"), "remaining": budget.get("remaining")}),
            "attributes_json": json.dumps(c.get("attributes") or {}),
            "tags_json":       json.dumps(c.get("tags") or []),
            "coupon_code":     (c.get("couponSettings") or {}).get("couponPattern", ""),
            "loaded_at":       loaded_at,
        })
    _load(campaign_rows, "campaigns_raw", campaigns_schema, truncate=True)
    logger.info("Loaded %d campaigns", len(campaign_rows))

    # Write output metadata
    import os
    with open(campaigns_loaded.path, "w") as f:
        f.write(str(len(campaign_rows)))

    # ── Sessions ──────────────────────────────────────────────────────────
    total_sessions = 0
    batch: list[dict] = []
    first = True

    for s in _paginate(
        f"applications/{talone_app_id}/sessions",
        {"state": "closed", "createdAfter": since.isoformat(), "pageSize": 1000},
    ):
        cart_items = s.get("cartItems") or []
        categories = list({item.get("category", "").lower() for item in cart_items if item.get("category")})
        batch.append({
            "id":                   s.get("id", ""),
            "customer_profile_id":  s.get("customerProfileId"),
            "total":                float(s.get("total") or 0.0),
            "coupon_codes":         json.dumps(s.get("couponCodes") or []),
            "effects_json":         json.dumps(s.get("effects") or []),
            "cart_item_categories": json.dumps(categories),
            "created":              s.get("created"),
            "state":                s.get("state", ""),
            "loaded_at":            loaded_at,
        })
        if len(batch) >= 5000:
            _load(batch, "sessions_raw", sessions_schema, truncate=first)
            total_sessions += len(batch)
            batch = []
            first = False

    if batch:
        _load(batch, "sessions_raw", sessions_schema, truncate=first)
        total_sessions += len(batch)

    logger.info("Loaded %d sessions", total_sessions)
    with open(sessions_loaded.path, "w") as f:
        f.write(str(total_sessions))
