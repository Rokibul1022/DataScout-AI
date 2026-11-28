"""Wikimedia Commons search adapter.

Wikimedia's robot policy requires clients to identify themselves with contact
details in the User-Agent. Without a configured contact string this adapter
reports not_configured; a request sent without one was refused with HTTP 403.
Unverified against the live API.
"""

from __future__ import annotations

import time
from typing import Callable

import httpx

from ..acquisition.retry import FatalError, RetryableError, RetryPolicy
from ..eligibility.licenses import normalize_license
from ..models import A_NOT_CONFIGURED, utcnow
from .base import AdapterResult, SearchAdapter, as_float, as_int, clean, error_result, get_json, ok_result

API = "https://commons.wikimedia.org/w/api.php"


class WikimediaCommonsAdapter(SearchAdapter):
    name = "wikimedia_commons"

    def __init__(
        self,
        client: httpx.Client,
        *,
        contact: str | None,
        policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client, self.contact, self.policy, self.sleep = client, contact, policy, sleep

    def search(self, query: str, category: str, limit: int) -> AdapterResult:
        if not self.contact:
            return AdapterResult(
                status=A_NOT_CONFIGURED,
                detail="search.contact is not set; Wikimedia requires contact details in the User-Agent",
            )
        counter = [0]
        params = {
            "action": "query", "format": "json", "formatversion": "2", "generator": "search",
            "gsrsearch": f"filetype:video {query}", "gsrnamespace": "6", "gsrlimit": str(min(limit, 50)),
            "prop": "imageinfo", "iiprop": "url|size|mime|user|timestamp|extmetadata|sha1",
            "iiextmetadatafilter": "License|LicenseShortName|ImageDescription|Artist",
        }
        headers = {"User-Agent": f"video-agent/0.1 ({self.contact}) python-httpx"}
        try:
            data, body_hash = get_json(self.client, API, params=params, headers=headers, policy=self.policy,
                                       sleep=self.sleep, counter=counter)
            pages = (data.get("query") or {}).get("pages") or []
        except (FatalError, RetryableError) as exc:
            return error_result(exc, counter[0])
        except (AttributeError, TypeError) as exc:
            return error_result(FatalError(f"unexpected response shape: {type(exc).__name__}", category="malformed"))
        candidates, evidence = [], {}
        for page in pages:
            info = (page.get("imageinfo") or [None])[0] if isinstance(page, dict) else None
            if not info or not str(info.get("mime", "")).startswith("video/"):
                continue
            title = str(page.get("title", "")).replace(" ", "_")
            ext = info.get("extmetadata") or {}
            license_raw = (ext.get("License") or {}).get("value")
            candidates.append(
                {
                    "platform": "wikimedia_commons",
                    "platform_video_id": title,
                    "url": info.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{title}",
                    "title": clean(page.get("title"), 500),
                    "description": clean((ext.get("ImageDescription") or {}).get("value"), 5000),
                    "uploader": clean(info.get("user"), 200),
                    "uploader_id": clean(info.get("user"), 200),
                    "published_at": clean(info.get("timestamp"), 40),
                    "duration_seconds": as_float(info.get("duration")),
                    "max_height": as_int(info.get("height")),
                    "license_raw": clean(license_raw, 100),
                    "license_normalized": normalize_license("wikimedia_commons", license_raw),
                    "restrictions": [],
                    "raw_metadata": {"mime": info.get("mime"), "size": info.get("size"), "sha1": info.get("sha1")},
                }
            )
            if info.get("url"):
                evidence[title] = {
                    "kind": "method", "evidence_type": "platform_official_download",
                    "platform": "wikimedia_commons", "method": "official_direct",
                    "created_by": "adapter:wikimedia_commons",
                    "detail": {
                        "endpoint": API, "response_field": "imageinfo[].url", "response_sha256": body_hash,
                        "download_url": info["url"], "retrieved_at": utcnow(),
                        "expected_sha1": info.get("sha1"), "expected_size": as_int(info.get("size")),
                    },
                }
        return ok_result(candidates, retries=counter[0], evidence=evidence)
