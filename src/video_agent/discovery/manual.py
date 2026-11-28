"""Manual URL-list intake. Works for every platform, with or without search."""

from __future__ import annotations

import re
from pathlib import Path

from ..ids import canonicalize_url, video_url
from ..models import is_category

# The query recorded for every candidate that came from a hand-made list.
MANUAL_QUERY = "manual url list"
_YOUTUBE_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def read_url_list(path: str | Path) -> tuple[list[dict], list[str]]:
    """Parse a text file of `url` or `url <whitespace> category` lines.

    A bare 11-character YouTube video id is accepted in place of a URL, as in YouTube-GDD's
    videolist.txt. A trailing `# comment` is ignored.

    Returns (candidates, problems). Lines starting with # are comments.
    Metadata is left empty: a URL alone tells us nothing about the video.
    """
    candidates, problems = [], []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        if _YOUTUBE_ID.match(parts[0]) and "." not in parts[0]:
            parts[0] = f"https://www.youtube.com/watch?v={parts[0]}"
        url, category = parts[0], (parts[1] if len(parts) > 1 else None)
        if category is not None and not is_category(category):
            problems.append(f"line {number}: unknown category {category!r}")
            continue
        parsed = canonicalize_url(url)
        if parsed is None:
            problems.append(f"line {number}: not a recognised video URL")
            continue
        platform, vid = parsed
        candidates.append(
            {
                "platform": platform,
                "platform_video_id": vid,
                "url": video_url(platform, vid),
                "category": category,
                "license_normalized": "unknown",
                "restrictions": [],
            }
        )
    return candidates, problems
