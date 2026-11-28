"""Stable identifiers and URL canonicalisation."""

from __future__ import annotations

import hashlib
import re
from urllib.parse import parse_qs, unquote, urlparse

_YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def candidate_id(platform: str, platform_video_id: str) -> str:
    return hashlib.sha1(f"{platform}:{platform_video_id}".encode("utf-8")).hexdigest()[:16]


def frame_id(cand_id: str, timestamp_ms: int) -> str:
    if timestamp_ms < 0:
        raise ValueError("timestamp_ms must be non-negative")
    return f"{cand_id}_{timestamp_ms:010d}"


def canonicalize_url(url: str) -> tuple[str, str] | None:
    """Return (platform, platform_video_id) for a recognised video URL, else None.

    Tracking parameters and URL shape differences are ignored, so the same
    video reached through different URLs yields one candidate.
    """
    if not isinstance(url, str):
        return None
    url = url.strip()
    if not url:
        return None
    if "://" not in url:
        url = "https://" + url
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if host.startswith("www.") or host.startswith("m."):
        host = host.split(".", 1)[1]
    path = parsed.path or ""

    if host in ("youtube.com", "music.youtube.com", "youtube-nocookie.com"):
        if path == "/watch":
            vid = parse_qs(parsed.query).get("v", [""])[0]
        else:
            m = re.match(r"^/(?:shorts|embed|v|live)/([^/?#]+)", path)
            vid = m.group(1) if m else ""
        return ("youtube", vid) if _YT_ID.match(vid) else None
    if host == "youtu.be":
        vid = path.lstrip("/").split("/")[0]
        return ("youtube", vid) if _YT_ID.match(vid) else None
    if host in ("vimeo.com", "player.vimeo.com"):
        m = re.search(r"/(\d{4,})(?:/|$)", path)
        return ("vimeo", m.group(1)) if m else None
    if host in ("bilibili.com", "b23.tv"):
        m = re.search(r"/video/(BV[0-9A-Za-z]{10}|av\d+)", path)
        return ("bilibili", m.group(1)) if m else None
    if host == "archive.org":
        m = re.match(r"^/(?:details|download)/([A-Za-z0-9._-]+)", path)
        return ("internet_archive", m.group(1)) if m else None
    if host == "commons.wikimedia.org":
        m = re.match(r"^/wiki/(File:.+)$", path)
        if m:
            return ("wikimedia_commons", unquote(m.group(1)).replace(" ", "_"))
        return None
    return None


def video_url(platform: str, platform_video_id: str) -> str:
    if platform == "youtube":
        return f"https://www.youtube.com/watch?v={platform_video_id}"
    if platform == "vimeo":
        return f"https://vimeo.com/{platform_video_id}"
    if platform == "bilibili":
        return f"https://www.bilibili.com/video/{platform_video_id}"
    if platform == "internet_archive":
        return f"https://archive.org/details/{platform_video_id}"
    if platform == "wikimedia_commons":
        return f"https://commons.wikimedia.org/wiki/{platform_video_id}"
    if platform == "pixabay":
        return f"https://pixabay.com/videos/id-{platform_video_id}/"
    if platform == "peertube":
        uuid, _, host = platform_video_id.partition("@")
        return f"https://{host}/w/{uuid}"
    if platform == "local":
        return f"file-import:{platform_video_id}"
    raise ValueError(f"unknown platform {platform!r}")
