"""Vimeo API search adapter.

Verified live on 2026-10-13 with a free-account token (scope `private public`):
search and the license field work. Download links are not returned for this
scope, so Vimeo is discovery-only here.
"""

from __future__ import annotations

import time
from typing import Callable

import httpx

from ..acquisition.retry import FatalError, RetryableError, RetryPolicy
from ..eligibility.licenses import normalize_license
from ..ids import video_url
from ..models import A_NOT_CONFIGURED
from .base import AdapterResult, SearchAdapter, as_float, as_int, clean, error_result, get_json, ok_result
from .quota import ApiCache
from .query_planner import short_queries

API = "https://api.vimeo.com"
PAGE_SIZE = 50


class VimeoAdapter(SearchAdapter):
    name = "vimeo"

    def __init__(
        self,
        access_token: str | None,
        client: httpx.Client,
        *,
        license_filter: str | None = None,
        policy: RetryPolicy = RetryPolicy(max_attempts=5, base_seconds=5, max_seconds=60),
        sleep: Callable[[float], None] = time.sleep,
        min_interval: float = 1.5,
        cache: ApiCache | None = None,
    ) -> None:
        self.token, self.client, self.policy, self.sleep = access_token, client, policy, sleep
        self.license_filter = license_filter
        # The API allows 50 requests per window; spacing requests keeps a 26-query run under it.
        self.min_interval, self.cache = min_interval, cache
        self._last = 0.0

    def search(self, query: str, category: str, limit: int) -> AdapterResult:
        if not self.token:
            return AdapterResult(status=A_NOT_CONFIGURED, detail="VIMEO_ACCESS_TOKEN is not set")
        # Vimeo's search needs every word to match, so a long natural-language query often returns
        # nothing. When it returns too little, retry with short concept queries ("cctv rifle").
        found: list[dict] = []
        retries = 0
        seen: set[str] = set()
        for text in [query, *short_queries(query, category=category)]:
            if len(found) >= min(5, limit):
                break
            result = self._one(text)
            if result.status != "ok":
                if not found:
                    return result
                break
            retries += result.retries
            for c in result.candidates:
                if c["platform_video_id"] not in seen:
                    seen.add(c["platform_video_id"])
                    found.append(c)
        return ok_result(found[:limit], retries=retries)

    def _one(self, query: str) -> AdapterResult:
        key = {"platform": "vimeo", "query": query, "filter": self.license_filter}
        if self.cache is not None:
            cached = self.cache.get(**key)
            if cached is not None:
                return ok_result(cached, detail="served from cache")
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            self.sleep(wait)
        self._last = time.monotonic()
        counter = [0]
        params: dict[str, object] = {"query": query, "per_page": PAGE_SIZE, "page": 1}
        if self.license_filter:
            params["filter"] = self.license_filter
        try:
            data, _ = get_json(
                self.client,
                f"{API}/videos",
                params=params,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Accept": "application/vnd.vimeo.*+json;version=3.4",
                },
                policy=self.policy,
                sleep=self.sleep,
                counter=counter,
            )
            items = data.get("data") or []
            candidates = [normalize_vimeo(item) for item in items if isinstance(item, dict)]
        except (FatalError, RetryableError) as exc:
            return error_result(exc, counter[0])
        except (AttributeError, TypeError, KeyError) as exc:
            return error_result(FatalError(f"unexpected response shape: {type(exc).__name__}", category="malformed"))
        found = [c for c in candidates if c]
        if self.cache is not None:
            self.cache.put(found, **key)
        return ok_result(found, retries=counter[0])


def normalize_vimeo(item: dict) -> dict | None:
    uri = item.get("uri") or ""
    vid = uri.rsplit("/", 1)[-1]
    if not vid.isdigit():
        return None
    user = item.get("user") or {}
    privacy = item.get("privacy") or {}
    restrictions = []
    view = privacy.get("view")
    if view == "password":
        restrictions.append("password_protected")
    elif view not in (None, "anybody"):
        restrictions.append("private")
    license_raw = item.get("license")
    tags = [t.get("name") for t in (item.get("tags") or []) if isinstance(t, dict) and t.get("name")]
    description = clean(item.get("description"), 4800) or ""
    if tags:
        description = (description + " Tags: " + ", ".join(str(t) for t in tags[:30])).strip()
    return {
        "platform": "vimeo",
        "platform_video_id": vid,
        "url": video_url("vimeo", vid),
        "title": clean(item.get("name"), 500),
        "description": clean(description or None, 5000),
        "uploader": clean(user.get("name"), 200),
        "uploader_id": clean((user.get("uri") or "").rsplit("/", 1)[-1] or None, 100),
        "published_at": clean(item.get("created_time"), 40),
        "duration_seconds": as_float(item.get("duration")),
        "max_height": as_int(item.get("height")),
        "license_raw": clean(license_raw, 100),
        "license_normalized": normalize_license("vimeo", license_raw),
        "restrictions": restrictions,
        # `download_enabled` is the uploader's own setting. It is not a download link and does
        # not make a candidate eligible: the API returned no links for this token's scope.
        "raw_metadata": {"privacy": privacy, "uploader_download_enabled": bool(privacy.get("download"))},
    }
