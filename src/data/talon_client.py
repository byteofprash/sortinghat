"""
Talon.one Management API client.

Handles authentication, pagination, and rate-limit-safe retries for
fetching campaigns and customer sessions from the Management API.

Auth:  Authorization: ApiKey-v1 {api_key}
Docs:  https://docs.talon.one/management-api
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


class TalonClient:
    """
    Thin wrapper around the Talon.one Management API.
    All list endpoints are iterable via the _paginate() generator.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        app_id: int = 1,
        page_size: int = 1000,
        timeout: int = 30,
        inter_page_sleep: float = 0.1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.app_id = app_id
        self.page_size = page_size
        self.timeout = timeout
        self.inter_page_sleep = inter_page_sleep

        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"ApiKey-v1 {api_key}",
                "Content-Type": "application/json",
            }
        )

        retry_strategy = Retry(
            total=5,
            backoff_factor=2,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    # ── Low-level helpers ────────────────────────────────────────────────────

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict:
        url = f"{self.base_url}/v1/{path.lstrip('/')}"
        response = self._session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def _paginate(
        self, path: str, result_key: str, extra_params: dict | None = None
    ) -> Iterator[dict]:
        """
        Generic pagination loop.

        Talon.one paginates via `pageSize` + `skip` query params.
        Iteration stops when `data` is empty or `skip >= totalResultSize`.
        """
        params: dict[str, Any] = {"pageSize": self.page_size, **(extra_params or {})}
        skip = 0

        while True:
            params["skip"] = skip
            data = self._get(path, params)
            items: list[dict] = data.get(result_key, [])

            if not items:
                break

            yield from items

            total: int = data.get("totalResultSize", 0)
            skip += len(items)

            if skip >= total:
                break

            time.sleep(self.inter_page_sleep)

    # ── Public API ───────────────────────────────────────────────────────────

    def get_campaigns(self, state: str = "enabled") -> list[dict]:
        """
        Return all campaigns for the configured application.

        Fields used downstream:
          id, name, state, startTime, endTime,
          budget (total + remaining), tags, attributes,
          couponSettings.couponPattern (for coupon_code resolution).

        With ~100 campaigns this fits comfortably in memory as a list.
        """
        logger.info("Fetching campaigns [state=%s, app_id=%d]", state, self.app_id)
        campaigns = list(
            self._paginate(
                f"applications/{self.app_id}/campaigns",
                "data",
                {"state": state},
            )
        )
        logger.info("Fetched %d campaigns", len(campaigns))
        return campaigns

    def get_sessions(
        self,
        since: datetime,
        until: datetime | None = None,
        state: str = "closed",
    ) -> Iterator[dict]:
        """
        Yield closed customer sessions page by page.

        Fields used downstream:
          id, customerProfileId, total,
          couponCodes (array of strings),
          cartItems   (list of {productId, name, type, quantity, price, category}),
          effects     (list of {campaignId, ...} — applied rule effects),
          created, state.

        `state=closed` means the session was finalised (transaction completed).
        We skip `open` and `cancelled` sessions as they have no settled purchase.
        """
        params: dict[str, Any] = {
            "state": state,
            "createdAfter": since.isoformat(),
        }
        if until:
            params["createdBefore"] = until.isoformat()

        logger.info(
            "Streaming sessions [state=%s, since=%s, until=%s]",
            state,
            since.date(),
            until.date() if until else "now",
        )
        yield from self._paginate(
            f"applications/{self.app_id}/sessions",
            "data",
            params,
        )

    def get_campaign_by_id(self, campaign_id: int) -> dict:
        """Fetch a single campaign by ID (used for spot-checks)."""
        return self._get(f"applications/{self.app_id}/campaigns/{campaign_id}")

    def ping(self) -> bool:
        """Return True if the API is reachable and credentials are valid."""
        try:
            self._get(f"applications/{self.app_id}")
            return True
        except requests.HTTPError as exc:
            logger.warning("Talon.one ping failed: %s", exc)
            return False
