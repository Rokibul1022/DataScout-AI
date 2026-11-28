"""Shared search-adapter interface and HTTP helper."""

from __future__ import annotations

import hashlib
import json
import re
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from ..acquisition.retry import FatalError, RetryableError, RetryPolicy, retry_call
from ..logging_utils import redact, sanitize_text
from ..models import A_ERROR, A_OK


@dataclass
class AdapterResult:
    """What a search returned. `status` is ok, not_configured, unsupported or error."""

    status: str
    candidates: list[dict[str, Any]] = field(default_factory=list)
    detail: str = ""
    error_category: str | None = None
    # platform_official_download evidence proposed by the adapter, keyed by platform_video_id
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    retries: int = 0


class SearchAdapter(ABC):
    name: str = ""
    search_method: str = "official_api"
    # None serves every category; a tuple restricts the adapter to those categories.
    categories: tuple[str, ...] | None = None

    @abstractmethod
    def search(self, query: str, category: str, limit: int) -> AdapterResult:
        """Search the platform. Must not raise for platform or network failures."""


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds to wait: Retry-After, or else the time until X-RateLimit-Reset (capped at 2 minutes)."""
    value = response.headers.get("Retry-After")
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            return None
    reset = response.headers.get("X-RateLimit-Reset")
    if reset:
        try:
            when = datetime.fromisoformat(reset.replace("Z", "+00:00"))
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return min(120.0, max(0.0, (when - datetime.now(timezone.utc)).total_seconds() + 1.0))
        except ValueError:
            return None
    return None


def get_json(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    policy: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
    quota_markers: tuple[str, ...] = (),
    counter: list[int] | None = None,
    timeout: float | None = None,
) -> tuple[Any, str]:
    """GET a JSON document with bounded retries. Returns (parsed, sha256 of the body).

    Raises FatalError or RetryableError (after retries are exhausted) with a failure category.
    """

    def attempt() -> tuple[Any, str]:
        try:
            response = client.get(url, params=params, headers=headers,
                                  **({"timeout": timeout} if timeout else {}))
        except httpx.TimeoutException as exc:
            raise RetryableError("request timed out", category="timeout") from exc
        except httpx.HTTPError as exc:
            raise RetryableError(f"network error: {type(exc).__name__}", category="network") from exc
        status = response.status_code
        body = response.text
        if status == 429:
            raise RetryableError("rate limited", category="rate_limit", retry_after=_retry_after(response))
        if status in (401, 403):
            if any(marker in body for marker in quota_markers):
                raise FatalError("API quota exhausted", category="quota")
            raise FatalError(f"HTTP {status}: access refused", category="auth")
        if status >= 500:
            raise RetryableError(f"HTTP {status}", category="server", retry_after=_retry_after(response))
        if status >= 400:
            raise FatalError(f"HTTP {status}", category="client_error")
        if not body.strip():
            raise FatalError("empty response body", category="malformed")
        try:
            return json.loads(body), hashlib.sha256(response.content).hexdigest()
        except ValueError as exc:
            raise FatalError("response is not valid JSON", category="malformed") from exc

    def on_retry(n: int, exc: RetryableError, delay: float) -> None:
        if counter is not None:
            counter[0] += 1

    return retry_call(attempt, policy, sleep=sleep, on_retry=on_retry)


def error_result(exc: Exception, retries: int = 0) -> AdapterResult:
    category = getattr(exc, "category", "error")
    return AdapterResult(status=A_ERROR, detail=redact(str(exc)), error_category=category, retries=retries)


def ok_result(candidates: list[dict[str, Any]], retries: int = 0, **kwargs: Any) -> AdapterResult:
    return AdapterResult(status=A_OK, candidates=candidates, retries=retries, **kwargs)


_ISO_DURATION = re.compile(
    r"^P(?:(?P<d>\d+)D)?(?:T(?:(?P<h>\d+)H)?(?:(?P<m>\d+)M)?(?:(?P<s>\d+(?:\.\d+)?)S)?)?$"
)


def parse_iso8601_duration(value: str | None) -> float | None:
    if not value or not isinstance(value, str):
        return None
    match = _ISO_DURATION.match(value)
    if not match:
        return None
    parts = {k: float(v) if v else 0.0 for k, v in match.groupdict().items()}
    return parts["d"] * 86400 + parts["h"] * 3600 + parts["m"] * 60 + parts["s"]


def clean(value: Any, max_len: int = 2000) -> str | None:
    return sanitize_text(value, max_len)


def as_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
