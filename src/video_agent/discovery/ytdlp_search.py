"""Keyless search fallback through yt-dlp. Decided: off.

This scrapes platform search pages and is not an official API. It runs only
when search.ytdlp_search_fallback is true, which defaults to false.
"""

from __future__ import annotations

from ..ids import video_url
from ..models import A_UNSUPPORTED
from .base import AdapterResult, SearchAdapter, as_float, clean, error_result, ok_result

_PREFIX = {"youtube": "ytsearch", "bilibili": "bilisearch"}


class YtDlpSearchAdapter(SearchAdapter):
    search_method = "ytdlp_search"

    def __init__(self, platform: str, *, enabled: bool) -> None:
        self.name, self.platform, self.enabled = platform, platform, enabled

    def search(self, query: str, category: str, limit: int) -> AdapterResult:
        if not self.enabled:
            return AdapterResult(status=A_UNSUPPORTED, detail="yt-dlp search fallback is disabled")
        if self.platform not in _PREFIX:
            return AdapterResult(status=A_UNSUPPORTED, detail="no keyless search for this platform")
        try:
            import yt_dlp  # optional extra
        except ImportError:
            return AdapterResult(status=A_UNSUPPORTED, detail="yt-dlp is not installed")
        options = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(f"{_PREFIX[self.platform]}{limit}:{query}", download=False)
        except Exception as exc:  # yt-dlp raises many types
            return error_result(exc)
        candidates = []
        for entry in (info or {}).get("entries") or []:
            if not entry or not entry.get("id"):
                continue
            candidates.append(
                {
                    "platform": self.platform,
                    "platform_video_id": str(entry["id"]),
                    "url": video_url(self.platform, str(entry["id"])),
                    "title": clean(entry.get("title"), 500),
                    "uploader": clean(entry.get("uploader") or entry.get("channel"), 200),
                    "uploader_id": clean(entry.get("channel_id"), 100),
                    "duration_seconds": as_float(entry.get("duration")),
                    "license_normalized": "unknown",
                    "restrictions": [],
                }
            )
        return ok_result(candidates)
