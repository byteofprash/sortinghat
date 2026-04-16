"""
BigQuery data loader.

Writes raw Talon.one data into BigQuery and executes SQL transform files.
All tables are fully refreshed on each pipeline run to keep logic simple
and avoid accumulating duplicate rows.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from google.cloud import bigquery

logger = logging.getLogger(__name__)

# ── BQ table schemas ─────────────────────────────────────────────────────────

_CAMPAIGNS_SCHEMA = [
    bigquery.SchemaField("id",               "INTEGER",   mode="REQUIRED"),
    bigquery.SchemaField("name",             "STRING"),
    bigquery.SchemaField("state",            "STRING"),
    bigquery.SchemaField("start_time",       "STRING"),   # ISO timestamp string
    bigquery.SchemaField("end_time",         "STRING"),
    bigquery.SchemaField("budget_json",      "STRING"),   # JSON: {total, remaining}
    bigquery.SchemaField("attributes_json",  "STRING"),   # JSON: campaign attributes
    bigquery.SchemaField("tags_json",        "STRING"),   # JSON array of tag strings
    bigquery.SchemaField("coupon_code",      "STRING"),
    bigquery.SchemaField("loaded_at",        "TIMESTAMP"),
]

_SESSIONS_SCHEMA = [
    bigquery.SchemaField("id",                    "STRING",  mode="REQUIRED"),
    bigquery.SchemaField("customer_profile_id",   "STRING"),
    bigquery.SchemaField("total",                 "FLOAT64"),
    bigquery.SchemaField("coupon_codes",          "STRING"),  # JSON array
    bigquery.SchemaField("effects_json",          "STRING"),  # JSON array of effect objects
    bigquery.SchemaField("cart_item_categories",  "STRING"),  # JSON array of category strings
    bigquery.SchemaField("created",               "TIMESTAMP"),
    bigquery.SchemaField("state",                 "STRING"),
    bigquery.SchemaField("loaded_at",             "TIMESTAMP"),
]


class BigQueryLoader:
    """
    Writes raw Talon.one data to BigQuery raw tables and runs SQL transforms.

    Strategy: WRITE_TRUNCATE for all raw tables on each pipeline run.
    This guarantees idempotency — a re-run produces identical results.
    """

    def __init__(
        self,
        project_id: str,
        dataset: str,
        location: str = "US",
    ) -> None:
        self.project_id = project_id
        self.dataset = dataset
        self.location = location
        self.client = bigquery.Client(project=project_id)
        self._dataset_ref = f"{project_id}.{dataset}"
        self._ensure_dataset()

    # ── Setup ────────────────────────────────────────────────────────────────

    def _ensure_dataset(self) -> None:
        ds = bigquery.Dataset(self._dataset_ref)
        ds.location = self.location
        self.client.create_dataset(ds, exists_ok=True)

    def _table_ref(self, table_name: str) -> str:
        return f"{self._dataset_ref}.{table_name}"

    # ── Raw table writes ─────────────────────────────────────────────────────

    def load_campaigns(self, campaigns: list[dict]) -> int:
        """
        Truncate and reload campaigns_raw with the current campaign list.
        ~100 rows — safe to fully truncate on each run.
        """
        rows = [self._normalize_campaign(c) for c in campaigns]
        self._load_rows(rows, "campaigns_raw", _CAMPAIGNS_SCHEMA, truncate=True)
        logger.info("Loaded %d campaigns into campaigns_raw", len(rows))
        return len(rows)

    def load_sessions(
        self,
        sessions: Iterator[dict],
        batch_size: int = 5_000,
    ) -> int:
        """
        Truncate-and-reload sessions_raw for the lookback window.

        Processes `sessions` as a generator to avoid loading all pages into
        memory. Writes in batches of `batch_size` rows.

        On the first batch we WRITE_TRUNCATE; subsequent batches WRITE_APPEND
        (within the same run). This means sessions_raw always reflects exactly
        what the pipeline ingested, no duplicates across re-runs.
        """
        total = 0
        batch: list[dict] = []
        first_batch = True

        for raw_session in sessions:
            batch.append(self._normalize_session(raw_session))
            if len(batch) >= batch_size:
                disposition = "WRITE_TRUNCATE" if first_batch else "WRITE_APPEND"
                self._load_rows(batch, "sessions_raw", _SESSIONS_SCHEMA,
                                truncate=(disposition == "WRITE_TRUNCATE"))
                total += len(batch)
                batch = []
                first_batch = False

        if batch:
            disposition = "WRITE_TRUNCATE" if first_batch else "WRITE_APPEND"
            self._load_rows(batch, "sessions_raw", _SESSIONS_SCHEMA,
                            truncate=(disposition == "WRITE_TRUNCATE"))
            total += len(batch)

        logger.info("Loaded %d sessions into sessions_raw", total)
        return total

    def _load_rows(
        self,
        rows: list[dict],
        table_name: str,
        schema: list[bigquery.SchemaField],
        truncate: bool = False,
    ) -> None:
        job_config = bigquery.LoadJobConfig(
            schema=schema,
            write_disposition=(
                bigquery.WriteDisposition.WRITE_TRUNCATE
                if truncate
                else bigquery.WriteDisposition.WRITE_APPEND
            ),
        )
        job = self.client.load_table_from_json(
            rows,
            self._table_ref(table_name),
            job_config=job_config,
        )
        job.result()  # blocks until complete
        if job.errors:
            raise RuntimeError(f"BQ load errors for {table_name}: {job.errors}")

    # ── SQL file runner ──────────────────────────────────────────────────────

    def run_sql_file(self, sql_path: str | Path, params: dict[str, Any]) -> bigquery.QueryJob:
        """
        Read a .sql file, substitute {key} placeholders with values from `params`,
        then execute as a BigQuery query job (blocks until complete).

        Raises RuntimeError on query failure.
        """
        sql = Path(sql_path).read_text()
        formatted = sql.format(**params)

        logger.info("Running SQL: %s", Path(sql_path).name)
        job = self.client.query(formatted)
        job.result()

        if job.errors:
            raise RuntimeError(
                f"BQ query failed [{Path(sql_path).name}]: {job.errors}"
            )
        logger.info("SQL complete [%s] bytes_processed=%s",
                    Path(sql_path).name, job.total_bytes_processed)
        return job

    def run_sql(self, sql: str, params: dict[str, Any] | None = None) -> bigquery.QueryJob:
        """Run an inline SQL string (with optional {key} substitution)."""
        formatted = sql.format(**(params or {}))
        job = self.client.query(formatted)
        job.result()
        if job.errors:
            raise RuntimeError(f"BQ inline query failed: {job.errors}")
        return job

    def table_row_count(self, table_name: str) -> int:
        """Return the current row count of a table (for validation)."""
        result = self.client.query(
            f"SELECT COUNT(*) AS n FROM `{self._table_ref(table_name)}`"
        ).result()
        return next(result).n

    # ── Normalisation helpers ────────────────────────────────────────────────

    def _normalize_campaign(self, raw: dict) -> dict:
        """
        Flatten a Talon.one campaign dict into a BigQuery-compatible row.
        Nested objects are stored as JSON strings.
        """
        from datetime import timezone
        from datetime import datetime as dt

        budget = raw.get("budget") or {}
        return {
            "id":              raw["id"],
            "name":            raw.get("name", ""),
            "state":           raw.get("state", ""),
            "start_time":      raw.get("startTime") or raw.get("start_time"),
            "end_time":        raw.get("endTime") or raw.get("end_time"),
            "budget_json":     json.dumps(
                                   {"total": budget.get("total"),
                                    "remaining": budget.get("remaining")}
                               ),
            "attributes_json": json.dumps(raw.get("attributes") or {}),
            "tags_json":       json.dumps(raw.get("tags") or []),
            "coupon_code":     (raw.get("couponSettings") or {}).get("couponPattern", ""),
            "loaded_at":       dt.now(timezone.utc).isoformat(),
        }

    def _normalize_session(self, raw: dict) -> dict:
        """
        Flatten a Talon.one session dict into a BigQuery-compatible row.

        cart_item_categories: extract unique category strings from cartItems.
        effects_json: serialise the effects list (contains campaignId fields).
        coupon_codes: serialise the couponCodes list.
        """
        from datetime import timezone
        from datetime import datetime as dt

        cart_items = raw.get("cartItems") or []
        categories = list({
            item.get("category", "").lower()
            for item in cart_items
            if item.get("category")
        })

        effects = raw.get("effects") or []
        coupon_codes = raw.get("couponCodes") or []

        return {
            "id":                   raw.get("id", ""),
            "customer_profile_id":  raw.get("customerProfileId") or raw.get("profileId"),
            "total":                float(raw.get("total") or 0.0),
            "coupon_codes":         json.dumps(coupon_codes),
            "effects_json":         json.dumps(effects),
            "cart_item_categories": json.dumps(categories),
            "created":              raw.get("created") or raw.get("createdAt"),
            "state":                raw.get("state", ""),
            "loaded_at":            dt.now(timezone.utc).isoformat(),
        }
