"""Internet Archive search adapter.

Uses the documented advancedsearch and metadata endpoints. Each item carries a
license URL and the archive issues a download link for every public file, so
this is the one source where a candidate can pass the whole permission gate
without a reviewer.

The archive's search requires every term to match, so a query is first split
into concepts with synonyms (see query_planner) and sent as a boolean search.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable
from urllib.parse import quote

import httpx

from ..acquisition.retry import FatalError, RetryableError, RetryPolicy
from ..models import A_ERROR, utcnow
from .base import AdapterResult, SearchAdapter, as_float, as_int, clean, error_result, get_json, ok_result
from .query_planner import check_category, lucene_variants, strong_text

SEARCH = "https://archive.org/advancedsearch.php"
METADATA = "https://archive.org/metadata/{identifier}"
DOWNLOAD = "https://archive.org/download/{identifier}/{name}"

_VIDEO_FORMATS = ("h.264", "MPEG4", "512Kb MPEG4", "h.264 IA", "Matroska", "WebM", "Ogg Video", "QuickTime")
_LICENSE = re.compile(r"creativecommons\.org/licenses/(by(?:-nc)?(?:-sa|-nd)?)/", re.I)
# Markers of a pirated rip. A Creative Commons tag on such an item is not credible.
_RIP_MARKERS = re.compile(
    r"\b(?:dvdrip|bdrip|brrip|bluray|blu-ray|webrip|web-dl|hdrip|hdtv|hdcam|camrip|x264|x265|xvid)\b", re.I)


def normalize_ia_license(url: str | None) -> str:
    """Map an Internet Archive licenseurl to a license-table key. Exact patterns only."""
    if not url or not isinstance(url, str):
        return "unknown"
    lowered = url.lower()
    if "creativecommons.org/publicdomain/zero/" in lowered:
        return "cc0"
    if "creativecommons.org/publicdomain/mark/" in lowered or "creativecommons.org/licenses/publicdomain" in lowered:
        return "public_domain"
    match = _LICENSE.search(lowered)
    if not match:
        return "unknown"
    return "cc_" + match.group(1).replace("-", "_")


def looks_like_a_rip(title: str | None) -> bool:
    return bool(title and _RIP_MARKERS.search(title))


def pick_video_file(files: list[dict[str, Any]], max_bytes: float) -> dict[str, Any] | None:
    """Choose one public video file: the largest that fits under the size cap."""
    usable = []
    for f in files:
        if not isinstance(f, dict) or f.get("private") in (True, "true"):
            continue
        if f.get("format") not in _VIDEO_FORMATS:
            continue
        size = as_int(f.get("size"))
        if not size or size > max_bytes:
            continue
        usable.append((size, f))
    if not usable:
        return None
    # Prefer mp4-family files over ogv/webm at similar size: they decode fastest.
    usable.sort(key=lambda sf: (str(sf[1].get("name", "")).lower().endswith(".mp4"), sf[0]))
    return usable[-1][1]


class InternetArchiveAdapter(SearchAdapter):
    name = "internet_archive"

    def __init__(
        self,
        client: httpx.Client,
        *,
        max_video_mb: float = 500,
        licensed_only: bool = True,
        policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], None] = time.sleep,
        pause_seconds: float = 0.3,
        workers: int = 4,
    ) -> None:
        self.client, self.policy, self.sleep = client, policy, sleep
        self.max_bytes = max_video_mb * 1024 * 1024
        self.licensed_only = licensed_only
        self.pause_seconds = pause_seconds
        self.workers = max(1, workers)

    def _docs(self, variant: str, limit: int, counter: list[int]) -> list[dict]:
        q = f"({variant}) AND mediatype:(movies)"
        if self.licensed_only:
            q += " AND licenseurl:(*creativecommons.org*)"
        params: list[tuple[str, str]] = [("q", q), ("rows", str(limit)), ("page", "1"), ("output", "json"),
                                         ("sort[]", "downloads desc")]
        for fld in ("identifier", "title", "licenseurl", "creator", "date", "description", "subject", "publicdate"):
            params.append(("fl[]", fld))
        data, _ = get_json(self.client, SEARCH, params=params, policy=self.policy, sleep=self.sleep,
                           counter=counter)
        return (data.get("response") or {}).get("docs") or []

    def _fetch_item(self, doc: dict, counter: list[int]) -> tuple[dict | None, dict | None, bool]:
        """Fetch one item's detail. Returns (candidate, evidence, failed)."""
        identifier = str(doc["identifier"])
        self.sleep(self.pause_seconds)
        url = METADATA.format(identifier=identifier)
        try:
            meta, body_hash = get_json(self.client, url, policy=self.policy, sleep=self.sleep, counter=counter)
        except (FatalError, RetryableError):
            return None, None, True
        if not isinstance(meta, dict):
            return None, None, True
        cand, ev = normalize_ia(doc, meta, url, body_hash, self.max_bytes)
        return cand, ev, False

    def search(self, query: str, category: str, limit: int) -> AdapterResult:
        counter = [0]
        variants = lucene_variants(query, category)
        if not variants:
            return ok_result([], detail="the query has no searchable concepts")
        candidates: list[dict] = []
        evidence: dict[str, dict] = {}
        seen: set[str] = set()
        failures = total_docs = prefiltered = 0
        try:
            for index, variant in enumerate(variants):
                # The relaxed form only runs when the strict one found too little.
                if index and len(candidates) >= min(3, limit):
                    break
                docs = self._docs(variant, limit, counter)
                total_docs += len(docs)
                todo: list[dict] = []
                for doc in docs:
                    if not isinstance(doc, dict) or not doc.get("identifier"):
                        continue
                    identifier = str(doc["identifier"])
                    if identifier in seen or not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", identifier):
                        continue
                    seen.add(identifier)
                    # Skip an item whose own title and description already contradict the category,
                    # before spending a detail request on it. An item with no text is not skipped.
                    subject = doc.get("subject")
                    if isinstance(subject, list):
                        subject = " ".join(str(s) for s in subject)
                    desc = doc.get("description")
                    if isinstance(desc, list):
                        desc = " ".join(str(d) for d in desc)
                    title = doc.get("title") if isinstance(doc.get("title"), str) else None
                    full = " ".join(str(x) for x in (title, desc, subject) if x)
                    strong = strong_text(title, f"{desc or ''} Tags: {subject or ''}")
                    if full.strip() and check_category(category, full, strong, query=query).verdict == "mismatch":
                        prefiltered += 1
                        continue
                    todo.append(doc)
                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    for cand, ev, failed in pool.map(lambda d: self._fetch_item(d, counter), todo):
                        if failed:
                            failures += 1
                        elif cand is not None and len(candidates) < limit:
                            candidates.append(cand)
                            if ev is not None:
                                evidence[cand["platform_video_id"]] = ev
        except (FatalError, RetryableError) as exc:
            return error_result(exc, counter[0])
        except (AttributeError, TypeError) as exc:
            return error_result(FatalError(f"unexpected response shape: {type(exc).__name__}", category="malformed"))
        if total_docs and not candidates and failures and failures + prefiltered == total_docs:
            return AdapterResult(status=A_ERROR, detail="all item metadata requests failed",
                                 error_category="network", retries=counter[0])
        notes = []
        if failures:
            notes.append(f"{failures} item metadata requests failed")
        if prefiltered:
            notes.append(f"{prefiltered} results skipped: their title or description contradicts the category")
        return ok_result(candidates, retries=counter[0], evidence=evidence, detail="; ".join(notes))


def normalize_ia(
    doc: dict, meta: dict, metadata_url: str, body_hash: str, max_bytes: float
) -> tuple[dict | None, dict | None]:
    identifier = str(doc["identifier"])
    md = meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {}
    files = meta.get("files") if isinstance(meta.get("files"), list) else []
    restrictions = []
    if meta.get("is_dark") or str(md.get("access-restricted-item", "")).lower() == "true":
        restrictions.append("login_required")
    chosen = pick_video_file(files, max_bytes)
    license_url = md.get("licenseurl") or doc.get("licenseurl")
    if isinstance(license_url, list):
        license_url = license_url[0] if license_url else None
    creator = md.get("creator") or doc.get("creator")
    if isinstance(creator, list):
        creator = ", ".join(str(c) for c in creator[:3])
    title = md.get("title") or doc.get("title")
    if isinstance(title, list):
        title = title[0] if title else None
    if looks_like_a_rip(title):
        restrictions.append("license_implausible")
    description = md.get("description") or doc.get("description")
    if isinstance(description, list):
        description = " ".join(str(d) for d in description)
    subject = md.get("subject")
    if isinstance(subject, str):
        subject = [s.strip() for s in subject.split(";")]
    text = re.sub(r"<[^>]+>", " ", str(description)) if description else ""
    if subject:
        text = (text + " Tags: " + ", ".join(str(s) for s in subject[:30])).strip()
    cand = {
        "platform": "internet_archive",
        "platform_video_id": identifier,
        "url": f"https://archive.org/details/{identifier}",
        "title": clean(title, 500),
        "description": clean(text or None, 5000),
        "uploader": clean(creator, 200),
        "uploader_id": clean(md.get("uploader") or creator, 200),
        "published_at": clean(md.get("date") or doc.get("date") or md.get("publicdate"), 40),
        "duration_seconds": as_float(chosen.get("length")) if chosen else None,
        "max_height": as_int(chosen.get("height")) if chosen else None,
        "license_raw": clean(license_url, 300),
        "license_normalized": normalize_ia_license(license_url),
        "restrictions": restrictions,
        "raw_metadata": {
            "file": {k: chosen.get(k) for k in ("name", "format", "size", "length", "sha1", "source")}
            if chosen
            else None,
            "collection": md.get("collection"),
        },
    }
    if chosen is None or restrictions:
        return cand, None
    evidence = {
        "kind": "method",
        "evidence_type": "platform_official_download",
        "platform": "internet_archive",
        "method": "official_direct",
        "created_by": "adapter:internet_archive",
        "detail": {
            "endpoint": metadata_url,
            "response_field": "files[].name",
            "response_sha256": body_hash,
            "download_url": DOWNLOAD.format(identifier=identifier, name=quote(str(chosen["name"]))),
            "retrieved_at": utcnow(),
            "expected_sha1": chosen.get("sha1"),
            "expected_size": as_int(chosen.get("size")),
        },
    }
    return cand, evidence
