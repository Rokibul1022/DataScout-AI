"""YouTube Data API v3 search adapter. Discovery only: no download method is permitted.

Each uncached query costs 101 quota units (search.list 100, videos.list 1).
Units are reserved in a ledger before each call, and every result is cached.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Sequence

import httpx

from ..acquisition.retry import FatalError, RetryableError, RetryPolicy
from ..eligibility.licenses import normalize_license
from ..ids import video_url
from ..models import A_NOT_CONFIGURED
from .base import (
    AdapterResult,
    SearchAdapter,
    as_int,
    clean,
    error_result,
    get_json,
    ok_result,
    parse_iso8601_duration,
)
from .quota import ApiCache, QuotaLedger
from .query_planner import check_category, strong_text

API = "https://www.googleapis.com/youtube/v3"
SEARCH_COST, VIDEOS_COST = 100, 1
PAGE_SIZE = 50
_HEIGHT = {"hd": 720, "sd": 480}
_QUOTA_MARKERS = ("quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded")
_VARIANT_KEYS = ("regionCode", "relevanceLanguage", "publishedAfter", "publishedBefore")


def _drop_excluded(candidates: list[dict], terms: Sequence[str]) -> list[dict]:
    """Remove results whose title or tags contain an excluded word. Used on cached results, so the
    exclusion costs no quota."""
    if not terms:
        return candidates
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms) + r")(?!\w)", re.I)
    return [c for c in candidates if not pattern.search(f"{c.get('title') or ''} {c.get('description') or ''}")]


class YouTubeAdapter(SearchAdapter):
    name = "youtube"

    def __init__(
        self,
        api_key: str | None,
        client: httpx.Client,
        *,
        language: str = "en",
        policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], None] = time.sleep,
        ledger: QuotaLedger | None = None,
        cache: ApiCache | None = None,
        exclude_terms: Sequence[str] = (),
        exclude_categories: Sequence[str] = (),
        variants: Sequence[dict[str, str]] = (),
        channels: Sequence[str] = (),
        channel_videos: int = 100,
    ) -> None:
        self.api_key, self.client, self.language = api_key, client, language
        self.policy, self.sleep = policy, sleep
        self.ledger, self.cache = ledger, cache
        self.exclude_terms = [t.strip().lower() for t in exclude_terms if t and t.strip()]
        self.exclude_categories = set(exclude_categories)
        self.variants = [dict(v) for v in variants]
        self.channels = [c.strip() for c in channels if c and c.strip()]
        self.channel_videos = channel_videos
        self._channel_cache: dict[str, list[dict]] = {}

    def _spend(self, units: int) -> None:
        if self.ledger is not None:
            self.ledger.spend(units)

    def _kwargs(self, counter: list[int]) -> dict[str, Any]:
        return dict(policy=self.policy, sleep=self.sleep, counter=counter, quota_markers=_QUOTA_MARKERS)

    def _fetch_details(self, ids: list[str], counter: list[int]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for start in range(0, len(ids), 50):
            chunk = ids[start:start + 50]
            self._spend(VIDEOS_COST)
            details, _ = get_json(
                self.client, f"{API}/videos",
                params={"part": "snippet,contentDetails,status", "id": ",".join(chunk), "key": self.api_key},
                **self._kwargs(counter))
            for item in details.get("items") or []:
                if isinstance(item, dict) and item.get("id"):
                    out[item["id"]] = item
        return out

    def _search_once(self, q: str, extra: dict[str, str], counter: list[int]) -> list[dict]:
        params = {"part": "snippet", "type": "video", "q": q, "maxResults": PAGE_SIZE,
                  "relevanceLanguage": self.language, "key": self.api_key}
        params.update({k: v for k, v in extra.items() if k in _VARIANT_KEYS and v})
        self._spend(SEARCH_COST)
        found, _ = get_json(self.client, f"{API}/search", params=params, **self._kwargs(counter))
        ids = [
            item["id"]["videoId"]
            for item in (found.get("items") or [])
            if isinstance(item, dict) and isinstance(item.get("id"), dict) and item["id"].get("videoId")
        ]
        by_id = self._fetch_details(ids, counter) if ids else {}
        return [normalize_youtube(by_id[vid]) for vid in ids if by_id.get(vid)]

    def _channel_uploads(self, channel: str, counter: list[int]) -> list[dict]:
        """Recent uploads of one channel, about 2 quota units per 50 videos, cached."""
        if channel in self._channel_cache:
            return self._channel_cache[channel]
        key = {"platform": "youtube", "channel": channel, "videos": self.channel_videos}
        cached = self.cache.get(**key) if self.cache is not None else None
        if cached is not None:
            self._channel_cache[channel] = cached
            return cached
        channel_id = channel
        if channel.startswith("@"):
            self._spend(VIDEOS_COST)
            data, _ = get_json(self.client, f"{API}/channels",
                               params={"part": "id", "forHandle": channel, "key": self.api_key},
                               **self._kwargs(counter))
            items = data.get("items") or []
            channel_id = items[0].get("id") if items and isinstance(items[0], dict) else ""
        if not re.fullmatch(r"UC[A-Za-z0-9_-]{22}", channel_id or ""):
            self._channel_cache[channel] = []
            return []
        playlist = "UU" + channel_id[2:]
        ids: list[str] = []
        token = None
        while len(ids) < self.channel_videos:
            params = {"part": "contentDetails", "playlistId": playlist, "maxResults": 50, "key": self.api_key}
            if token:
                params["pageToken"] = token
            self._spend(VIDEOS_COST)
            page, _ = get_json(self.client, f"{API}/playlistItems", params=params, **self._kwargs(counter))
            ids += [i["contentDetails"]["videoId"] for i in (page.get("items") or [])
                    if isinstance(i, dict) and (i.get("contentDetails") or {}).get("videoId")]
            token = page.get("nextPageToken")
            if not token:
                break
        by_id = self._fetch_details(ids[:self.channel_videos], counter)
        result = [normalize_youtube(by_id[v]) for v in ids if by_id.get(v)]
        if self.cache is not None:
            self.cache.put(result, **key)
        self._channel_cache[channel] = result
        return result

    def search(self, query: str, category: str, limit: int) -> AdapterResult:
        if not self.api_key:
            return AdapterResult(status=A_NOT_CONFIGURED, detail="YOUTUBE_API_KEY is not set")
        terms = self.exclude_terms if category in self.exclude_categories else []
        counter = [0]
        merged: dict[str, dict] = {}
        notes: list[str] = []
        try:
            # The base search, then each configured variant. The cache key of the base search does not
            # depend on the exclusion words, so results cached before they were set are still used.
            for variant in [{}] + self.variants:
                key = {"platform": "youtube", "query": query, "language": self.language}
                if variant:
                    key["variant"] = sorted(variant.items())
                cached = self.cache.get(**key) if self.cache is not None else None
                if cached is not None:
                    found = _drop_excluded(cached, terms)
                    notes.append("served from cache; no quota spent" if not variant else "variant from cache")
                else:
                    q = query + "".join(f" -{t}" for t in terms if " " not in t)
                    found = self._search_once(q, variant, counter)
                    if self.cache is not None:
                        self.cache.put(found, **key)
                for cand in found:
                    merged.setdefault(cand["platform_video_id"], cand)
            results = list(merged.values())[:limit]
            # Uploads of listed channels that fit this category: cheap, and not subject to search ranking.
            extra = 0
            for channel in self.channels:
                for cand in self._channel_uploads(channel, counter):
                    if cand["platform_video_id"] in merged:
                        continue
                    text = f"{cand.get('title') or ''} {cand.get('description') or ''}"
                    strong = strong_text(cand.get("title"), cand.get("description"))
                    lead = f"{cand.get('title') or ''} {(cand.get('description') or '').partition('Tags:')[0][:120]}"
                    if _drop_excluded([cand], terms) and check_category(category, text, strong, lead, query).verdict == "match":
                        merged[cand["platform_video_id"]] = cand
                        results.append(cand)
                        extra += 1
            if extra:
                notes.append(f"{extra} from listed channels")
        except (FatalError, RetryableError) as exc:
            if getattr(exc, "category", None) == "quota" and self.ledger is not None \
                    and "budget reached" not in str(exc):
                self.ledger.mark_exhausted()
            return error_result(exc, counter[0])
        except (AttributeError, TypeError, KeyError) as exc:
            return error_result(FatalError(f"unexpected response shape: {type(exc).__name__}", category="malformed"))
        return ok_result(results, retries=counter[0], detail="; ".join(dict.fromkeys(notes)))

    def check_key(self) -> tuple[bool, str]:
        """One cheap live call (1 unit) that proves the key works."""
        if not self.api_key:
            return False, "YOUTUBE_API_KEY is not set"
        try:
            self._spend(VIDEOS_COST)
            data, _ = get_json(self.client, f"{API}/videos",
                               params={"part": "id", "chart": "mostPopular", "maxResults": 1, "key": self.api_key},
                               policy=self.policy, sleep=self.sleep, quota_markers=_QUOTA_MARKERS)
        except (FatalError, RetryableError) as exc:
            return False, f"{getattr(exc, 'category', 'error')}: {exc}"
        if not isinstance(data, dict) or not data.get("items"):
            return False, "the API answered but returned no items"
        return True, "live key check passed"


def normalize_youtube(item: dict) -> dict:
    snippet = item.get("snippet") or {}
    content = item.get("contentDetails") or {}
    status = item.get("status") or {}
    vid = item["id"]
    restrictions = []
    if status.get("privacyStatus") == "private":
        restrictions.append("private")
    if (content.get("contentRating") or {}).get("ytRating") == "ytAgeRestricted":
        restrictions.append("age_gated")
    if (content.get("regionRestriction") or {}).get("blocked") or (
        content.get("regionRestriction") or {}
    ).get("allowed"):
        restrictions.append("geo_restricted")
    license_raw = status.get("license")
    tags = [str(t) for t in (snippet.get("tags") or [])[:30]]
    description = clean(snippet.get("description"), 4800) or ""
    if tags:
        description = (description + " Tags: " + ", ".join(tags)).strip()
    return {
        "platform": "youtube",
        "platform_video_id": vid,
        "url": video_url("youtube", vid),
        "title": clean(snippet.get("title"), 500),
        "description": clean(description or None, 5000),
        "uploader": clean(snippet.get("channelTitle"), 200),
        "uploader_id": clean(snippet.get("channelId"), 100),
        "published_at": clean(snippet.get("publishedAt"), 40),
        "duration_seconds": parse_iso8601_duration(content.get("duration")),
        "max_height": as_int(_HEIGHT.get(content.get("definition"))),
        "license_raw": clean(license_raw, 100),
        "license_normalized": normalize_license("youtube", license_raw),
        "restrictions": restrictions,
        "raw_metadata": {"status": status, "definition": content.get("definition")},
    }
