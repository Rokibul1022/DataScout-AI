"""API quota ledger and response cache, shared by all datasets under one data folder.

The ledger keeps a daily count of quota units spent so a run stops cleanly
before the platform refuses, and picks up again the next day. The cache stores
every search result so a repeated query costs nothing.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from ..acquisition.retry import FatalError


def quota_day(now: datetime | None = None) -> str:
    """The quota day. YouTube resets at midnight Pacific time."""
    now = now or datetime.now(timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        return now.astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat()
    except Exception:  # no time-zone database on this machine: fixed UTC-8
        return (now.astimezone(timezone.utc) - timedelta(hours=8)).date().isoformat()


class QuotaLedger:
    def __init__(self, path: Path, daily_limit: int, clock: Callable[[], datetime] | None = None) -> None:
        self.path, self.daily_limit = Path(path), int(daily_limit)
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def _load(self) -> dict[str, Any]:
        today = quota_day(self.clock())
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        if state.get("day") != today:
            state = {"day": today, "used": 0, "exhausted": False}
        return state

    def _save(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(self.path)

    def status(self) -> dict[str, Any]:
        state = self._load()
        remaining = 0 if state["exhausted"] else max(0, self.daily_limit - state["used"])
        return {**state, "daily_limit": self.daily_limit, "remaining": remaining}

    def spend(self, units: int) -> None:
        """Reserve units before a call. Raises a quota error instead of overspending."""
        state = self._load()
        if state["exhausted"] or state["used"] + units > self.daily_limit:
            raise FatalError(
                f"daily quota budget reached ({state['used']} of {self.daily_limit} units used on "
                f"{state['day']}); the search resumes after the quota resets", category="quota")
        state["used"] += units
        self._save(state)

    def mark_exhausted(self) -> None:
        """The platform itself said the quota is gone; stop until the next quota day."""
        state = self._load()
        state["exhausted"] = True
        self._save(state)


class ApiCache:
    def __init__(self, directory: Path, max_age_days: float = 30,
                 clock: Callable[[], datetime] | None = None) -> None:
        self.directory, self.max_age_days = Path(directory), max_age_days
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def _path(self, **params: Any) -> Path:
        digest = hashlib.sha1(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()
        return self.directory / f"{digest}.json"

    def get(self, **params: Any) -> Any | None:
        path = self._path(**params)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            fetched = datetime.fromisoformat(entry["fetched_at"])
        except (OSError, ValueError, KeyError):
            return None
        if self.clock() - fetched > timedelta(days=self.max_age_days):
            return None
        return entry["payload"]

    def put(self, payload: Any, **params: Any) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(**params)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fetched_at": self.clock().isoformat(), "params": params,
                                   "payload": payload}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
