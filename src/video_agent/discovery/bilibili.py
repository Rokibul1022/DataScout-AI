"""Bilibili: no official third-party search API is known, so search is unsupported.

Candidates can still be added from a manual URL list (see manual.py).
"""

from __future__ import annotations

from ..models import A_UNSUPPORTED
from .base import AdapterResult, SearchAdapter


class BilibiliAdapter(SearchAdapter):
    name = "bilibili"

    def search(self, query: str, category: str, limit: int) -> AdapterResult:
        return AdapterResult(
            status=A_UNSUPPORTED,
            detail="no official third-party search API is known; use a manual URL list",
        )
