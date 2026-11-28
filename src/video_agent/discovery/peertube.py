"""PeerTube search through SepiaSearch, the federated search of PeerTube instances.

Search is public, so no login, token or password is used. Each result names the instance that
hosts it; the video's file addresses come from that instance's own API and are recorded as
platform_official_download evidence, but only when the uploader left downloads enabled. A video's
licence is a per-video field. Unverified against the live service.
"""

from __future__ import annotations

import ipaddress
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from ..acquisition.retry import FatalError, RetryableError, RetryPolicy
from ..eligibility.licenses import normalize_license
from ..models import utcnow
from .base import AdapterResult, SearchAdapter, as_float, as_int, clean, error_result, get_json, ok_result
from .query_planner import check_category, strong_text
from .quota import ApiCache

SEARCH = "https://sepiasearch.org/api/v1/search/videos"
_UUID = re.compile(r"^[0-9a-fA-F-]{32,36}$")

# What each PeerTube licence id means: (non-commercial, share-alike, no-derivatives). Id 7 is a
# public-domain dedication. Instances report the label in a long form ("Attribution - Non Commercial")
# or a short one ("CC BY-NC-ND 4.0"); either must agree with the id.
_ID_FLAGS = {"1": (False, False, False), "2": (False, True, False), "3": (False, False, True),
             "4": (True, False, False), "5": (True, True, False), "6": (True, False, True)}


def _label_flags(label: str) -> tuple[bool, bool, bool] | str | None:
    """(nc, sa, nd) read from a label, "pd" for a public-domain label, or None when it is unreadable."""
    low = re.sub(r"[-_/]+", " ", label.lower())
    if "public domain" in low or re.search(r"\bcc0\b|\bzero\b", low):
        return "pd"
    if "attribution" in low:
        return ("commercial" in low, "share" in low, "deriv" in low)
    short = re.search(r"\bcc by((?: (?:nc|sa|nd))*)\b", low)
    if short:
        parts = short.group(1).split()
        return ("nc" in parts, "sa" in parts, "nd" in parts)
    return None


def safe_host(url: Any) -> str | None:
    """The host of an https URL that is a public-looking domain name, else None."""
    if not isinstance(url, str):
        return None
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host or "." not in host or host == "localhost":
        return None
    try:
        ipaddress.ip_address(host)
        return None                      # an address literal is not a PeerTube instance name
    except ValueError:
        pass
    return host if re.fullmatch(r"[a-z0-9.-]{3,253}", host) else None


def peertube_license(licence: Any) -> tuple[str, str | None]:
    """(license-table key, raw text) for a PeerTube licence object. A label that disagrees with
    its id is treated as unknown rather than trusted."""
    if not isinstance(licence, dict) or licence.get("id") is None:
        return "unknown", None
    lid, label = str(licence.get("id")), str(licence.get("label") or "")
    raw = f"{lid}:{label}"
    if lid not in _ID_FLAGS and lid != "7":
        return "unknown", raw
    if label:
        flags = _label_flags(label)
        expected = "pd" if lid == "7" else _ID_FLAGS[lid]
        if flags != expected:
            return "unknown", raw
    return normalize_license("peertube", lid), raw


def _files(detail: dict[str, Any]) -> list[dict[str, Any]]:
    files = list(detail.get("files") or [])
    for playlist in detail.get("streamingPlaylists") or []:
        if isinstance(playlist, dict):
            files += list(playlist.get("files") or [])
    return [f for f in files if isinstance(f, dict)]


def pick_file(detail: dict[str, Any], max_bytes: float, max_height: int = 720) -> dict[str, Any] | None:
    best: tuple[int, dict[str, Any]] | None = None
    for f in _files(detail):
        url = f.get("fileDownloadUrl") or f.get("fileUrl")
        height = as_int((f.get("resolution") or {}).get("id"))
        if not isinstance(url, str) or not url.startswith("https://") or not height or height > max_height:
            continue
        size = as_int(f.get("size"))
        if size and size > max_bytes:
            continue
        if best is None or height > best[0]:
            best = (height, f)
    return best[1] if best else None


def normalize_peertube(hit: dict[str, Any], detail: dict[str, Any] | None, detail_url: str | None,
                       body_hash: str | None, max_bytes: float
                       ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    host = safe_host(hit.get("url"))
    uuid = str(hit.get("uuid") or "")
    if host is None or not _UUID.match(uuid):
        return None, None
    tags = [str(t) for t in (hit.get("tags") or [])[:30]]
    description = clean(hit.get("description"), 4800) or ""
    if tags:
        description = (description + " Tags: " + ", ".join(tags)).strip()
    key, raw = peertube_license(hit.get("licence"))
    restrictions = []
    if detail is not None and detail.get("downloadEnabled") is False:
        restrictions.append("download_disabled")
    chosen = pick_file(detail, max_bytes) if detail is not None and not restrictions else None
    cand = {
        "platform": "peertube",
        "platform_video_id": f"{uuid}@{host}",
        "url": clean(hit.get("url"), 400),
        "title": clean(hit.get("name"), 500),
        "description": clean(description or None, 5000),
        "uploader": clean((hit.get("account") or {}).get("displayName") or (hit.get("account") or {}).get("name"), 200),
        "uploader_id": clean(f"{(hit.get('account') or {}).get('name')}@{host}", 200),
        "published_at": clean(hit.get("publishedAt"), 40),
        "duration_seconds": as_float(hit.get("duration")),
        "max_height": as_int(((chosen or {}).get("resolution") or {}).get("id")) if chosen else None,
        "license_raw": clean(raw, 200),
        "license_normalized": key,
        "restrictions": restrictions,
        "raw_metadata": {"host": host, "nsfw": hit.get("nsfw"), "language": (hit.get("language") or {}).get("id")},
    }
    if chosen is None or detail_url is None or body_hash is None:
        return cand, None
    evidence = {
        "kind": "method",
        "evidence_type": "platform_official_download",
        "platform": "peertube",
        "method": "official_direct",
        "created_by": "adapter:peertube",
        "detail": {
            "endpoint": detail_url,
            "response_field": "files[].fileDownloadUrl",
            "response_sha256": body_hash,
            "download_url": chosen.get("fileDownloadUrl") or chosen.get("fileUrl"),
            "retrieved_at": utcnow(),
            "expected_size": as_int(chosen.get("size")),
        },
    }
    return cand, evidence


class PeerTubeAdapter(SearchAdapter):
    name = "peertube"

    def __init__(
        self,
        client: httpx.Client,
        *,
        max_video_mb: float = 500,
        policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], None] = time.sleep,
        cache: ApiCache | None = None,
        pause_seconds: float = 0.1,
        workers: int = 8,
    ) -> None:
        self.client, self.policy, self.sleep, self.cache = client, policy, sleep, cache
        self.max_bytes = max_video_mb * 1024 * 1024
        self.pause_seconds, self.workers = pause_seconds, max(1, workers)
        # Instances are run by volunteers and many are slow or gone. One short attempt each, and an
        # instance that failed is not asked again in this run (a retry loop cost 20 minutes once).
        self.detail_policy = RetryPolicy(max_attempts=1, base_seconds=0.0, max_seconds=0.0, jitter=False)
        self.detail_timeout = 8.0
        self._bad_hosts: set[str] = set()

    def _detail(self, hit: dict[str, Any], counter: list[int]) -> tuple[dict | None, str | None, str | None]:
        host, uuid = safe_host(hit.get("url")), str(hit.get("uuid") or "")
        if host is None or not _UUID.match(uuid):
            return None, None, None
        url = f"https://{host}/api/v1/videos/{uuid}"
        if host in self._bad_hosts:
            return None, url, None
        self.sleep(self.pause_seconds)
        try:
            data, body_hash = get_json(self.client, url, policy=self.detail_policy, sleep=self.sleep,
                                       timeout=self.detail_timeout)
        except (FatalError, RetryableError):
            self._bad_hosts.add(host)
            return None, url, None
        return (data if isinstance(data, dict) else None), url, body_hash

    def search(self, query: str, category: str, limit: int) -> AdapterResult:
        q = " ".join(query.split())[:200]
        key = {"platform": "peertube", "query": q}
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
        params = {"search": q, "count": str(min(max(limit, 5), 50)), "start": "0", "sort": "-match",
                  "nsfw": "false"}
        try:
            data, _ = get_json(self.client, SEARCH, params=params, policy=self.policy, sleep=self.sleep,
                               counter=counter)
            hits = data.get("data") if isinstance(data, dict) else None
            if not isinstance(hits, list):
                raise FatalError("response has no data list", category="malformed")
        except (FatalError, RetryableError) as exc:
            return error_result(exc, counter[0])
        todo, skipped = [], 0
        for hit in hits:
            if not isinstance(hit, dict) or safe_host(hit.get("url")) is None or hit.get("isLive"):
                continue
            # A video with no licence cannot be used, so it is not worth a detail request.
            if peertube_license(hit.get("licence"))[0] == "unknown":
                skipped += 1
                continue
            title = hit.get("name") if isinstance(hit.get("name"), str) else None
            desc = hit.get("description") if isinstance(hit.get("description"), str) else ""
            tags = " ".join(str(t) for t in (hit.get("tags") or []))
            full = f"{title or ''} {desc} {tags}".strip()
            strong = strong_text(title, f"{desc} Tags: {tags}")
            if full and check_category(category, full, strong, query=query).verdict == "mismatch":
                skipped += 1
                continue
            todo.append(hit)
        candidates, evidence = [], {}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for hit, (detail, url, body_hash) in zip(todo, pool.map(lambda h: self._detail(h, counter), todo)):
                cand, ev = normalize_peertube(hit, detail, url, body_hash, self.max_bytes)
                if cand is None or len(candidates) >= limit:
                    continue
                candidates.append(cand)
                if ev is not None:
                    evidence[cand["platform_video_id"]] = ev
        if self.cache is not None:
            self.cache.put([{**c, "_evidence": evidence.get(c["platform_video_id"])} for c in candidates], **key)
        note = f"{skipped} results skipped (no licence or title contradicts the category)" if skipped else ""
        return ok_result(candidates, retries=counter[0], evidence=evidence, detail=note)
