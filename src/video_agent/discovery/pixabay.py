"""Pixabay video search through its official API. Stock footage, used for ordinary hard negatives.

The API returns a download address for each video in several sizes; that address is recorded as
platform_official_download evidence, which only an adapter may create. Reuse is governed by the
Pixabay Content License, which is entered in the license table as private research only: a license
covers copyright, not privacy, and Pixabay forbids redistributing its content stand-alone.
Unverified against the live API.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import httpx

from ..acquisition.retry import FatalError, RetryableError, RetryPolicy
from ..eligibility.licenses import normalize_license
from ..models import A_NOT_CONFIGURED, utcnow
from .base import AdapterResult, SearchAdapter, as_float, as_int, clean, error_result, get_json, ok_result
from .quota import ApiCache

API = "https://pixabay.com/api/videos/"
_SIZES = ("large", "medium", "small", "tiny")


def pick_size(videos: dict[str, Any], max_bytes: float, max_height: int = 720) -> tuple[str, dict[str, Any]] | None:
    """The tallest rendition at or under `max_height` (and `max_bytes` when the size is stated)."""
    best: tuple[int, str, dict[str, Any]] | None = None
    for name in _SIZES:
        entry = videos.get(name) if isinstance(videos, dict) else None
        if not isinstance(entry, dict):
            continue
        url, height = entry.get("url"), as_int(entry.get("height"))
        if not isinstance(url, str) or not url.startswith("https://") or not height or height > max_height:
            continue
        size = as_int(entry.get("size"))
        if size and size > max_bytes:
            continue
        if best is None or height > best[0]:
            best = (height, name, entry)
    return (best[1], best[2]) if best else None


def normalize_pixabay(hit: dict[str, Any], endpoint: str, body_hash: str, max_bytes: float
                      ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    vid = str(hit.get("id") or "").strip()
    if not vid.isdigit():
        return None, None
    tags = [t.strip() for t in str(hit.get("tags") or "").split(",") if t.strip()]
    chosen = pick_size(hit.get("videos") or {}, max_bytes)
    # The API has no title. The tags say what the clip shows, so they stand in for one.
    title = ", ".join(tags[:8]) or None
    cand = {
        "platform": "pixabay",
        "platform_video_id": vid,
        "url": clean(hit.get("pageURL"), 300) or f"https://pixabay.com/videos/id-{vid}/",
        "title": clean(title, 500),
        "description": clean(("Tags: " + ", ".join(tags)) if tags else None, 2000),
        "uploader": clean(hit.get("user"), 200),
        "uploader_id": clean(str(hit.get("user_id") or ""), 100) or None,
        "published_at": None,
        "duration_seconds": as_float(hit.get("duration")),
        "max_height": as_int(chosen[1].get("height")) if chosen else None,
        "license_raw": "Pixabay Content License",
        "license_normalized": normalize_license("pixabay", "Pixabay Content License"),
        "restrictions": [],
        "raw_metadata": {"type": hit.get("type"), "size_name": chosen[0] if chosen else None,
                         "views": hit.get("views"), "downloads": hit.get("downloads")},
    }
    if chosen is None:
        return cand, None
    name, entry = chosen
    evidence = {
        "kind": "method",
        "evidence_type": "platform_official_download",
        "platform": "pixabay",
        "method": "official_direct",
        "created_by": "adapter:pixabay",
        "detail": {
            "endpoint": endpoint,
            "response_field": f"hits[].videos.{name}.url",
            "response_sha256": body_hash,
            "download_url": entry["url"],
            "retrieved_at": utcnow(),
            "expected_size": as_int(entry.get("size")),
        },
    }
    return cand, evidence


class PixabayAdapter(SearchAdapter):
    name = "pixabay"
    # Stock footage is not surveillance footage; of the weapon groups it serves the ordinary hard
    # negatives only. It also serves free-text topics.
    categories = ("ordinary_hard_negative",)
    serves_topics = True

    def __init__(
        self,
        api_key: str | None,
        client: httpx.Client,
        *,
        max_video_mb: float = 500,
        policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], None] = time.sleep,
        cache: ApiCache | None = None,
    ) -> None:
        self.api_key, self.client, self.policy, self.sleep = api_key, client, policy, sleep
        self.max_bytes = max_video_mb * 1024 * 1024
        self.cache = cache

    def search(self, query: str, category: str, limit: int) -> AdapterResult:
        if not self.api_key:
            return AdapterResult(status=A_NOT_CONFIGURED, detail="PIXABAY_API_KEY is not set")
        q = " ".join(query.split())[:100]
        key = {"platform": "pixabay", "query": q}
        if self.cache is not None:
            cached = self.cache.get(**key)
            if cached is not None:
                candidates, evidence = [], {}
                for c in cached:
                    ev = c.pop("_evidence", None)
                    candidates.append(c)
                    if ev:
                        evidence[c["platform_video_id"]] = ev
                return ok_result(candidates[:limit], evidence=evidence, detail="served from cache")
        counter = [0]
        params = {"key": self.api_key, "q": q, "per_page": str(min(max(limit, 3), 100)),
                  "safesearch": "true", "video_type": "film"}
        try:
            data, body_hash = get_json(self.client, API, params=params, policy=self.policy, sleep=self.sleep,
                                       counter=counter)
            hits = data.get("hits") if isinstance(data, dict) else None
            if not isinstance(hits, list):
                raise FatalError("response has no hits list", category="malformed")
        except (FatalError, RetryableError) as exc:
            return error_result(exc, counter[0])
        candidates, evidence = [], {}
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            cand, ev = normalize_pixabay(hit, API, body_hash, self.max_bytes)
            if cand is None:
                continue
            candidates.append(cand)
            if ev is not None:
                evidence[cand["platform_video_id"]] = ev
        if self.cache is not None:
            self.cache.put([{**c, "_evidence": evidence.get(c["platform_video_id"])} for c in candidates], **key)
        return ok_result(candidates[:limit], retries=counter[0], evidence=evidence)
