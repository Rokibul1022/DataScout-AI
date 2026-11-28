"""What each query has been worth, remembered across runs.

A query that returned many results and almost none of them fit its category (by title and
description, not by looking at the footage) is not worth sending again to the same platform. The
numbers are kept in one small JSON file beside the shared API cache, so a new dataset starts with
what earlier runs learned. This is a metadata measure only: a title that sounds like CCTV can still
be a news graphic, and a real clip can have a vague title, so it only drops queries that have
clearly produced nothing.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping

from .query_planner import check_category, strong_text


def count_matches(category: str, candidates: Iterable[Mapping[str, Any]],
                  query: str | None = None) -> tuple[int, int]:
    """(results, results whose own metadata fits the category)."""
    total = hits = 0
    for c in candidates:
        total += 1
        title, desc = c.get("title"), c.get("description")
        text = f"{title or ''} {desc or ''}"
        lead = f"{title or ''} {(desc or '').partition('Tags:')[0][:120]}"
        if check_category(category, text, strong_text(title, desc), lead, query).verdict == "match":
            hits += 1
    return total, hits


class QueryYield:
    def __init__(self, path: Path | None, *, min_rate: float = 0.05, min_results: int = 30) -> None:
        self.path, self.min_rate, self.min_results = path, min_rate, min_results
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, int]] = {}
        if path is not None and Path(path).is_file():
            try:
                loaded = json.loads(Path(path).read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = {k: v for k, v in loaded.items() if isinstance(v, dict)}
            except (OSError, ValueError):
                self._data = {}

    @staticmethod
    def _key(platform: str, category: str, query: str) -> str:
        return f"{platform}|{category}|{query}"

    def record(self, platform: str, category: str, query: str, results: int, matches: int) -> None:
        with self._lock:
            old = self._data.get(self._key(platform, category, query), {"results": 0, "matches": 0, "runs": 0})
            # The latest run replaces the earlier one: a platform's ranking changes over time.
            self._data[self._key(platform, category, query)] = {
                "results": results, "matches": matches, "runs": old.get("runs", 0) + 1}

    def verdict(self, platform: str, category: str, query: str) -> tuple[bool, str]:
        """(skip, reason). A query is skipped only after it returned enough results to judge."""
        with self._lock:
            row = self._data.get(self._key(platform, category, query))
        if not row or row.get("results", 0) < self.min_results:
            return False, ""
        rate = row["matches"] / row["results"]
        if rate < self.min_rate:
            return True, (f"earlier run: only {row['matches']} of {row['results']} results "
                          f"({100 * rate:.0f}%) fit the category")
        return False, ""

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(self.path).with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=0), encoding="utf-8")
            tmp.replace(self.path)
