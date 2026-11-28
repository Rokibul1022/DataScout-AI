"""Bounded retries with exponential backoff and jitter, and a simple rate limiter."""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

T = TypeVar("T")


class RetryableError(Exception):
    """A failure worth retrying. `category` feeds the reliability metrics."""

    def __init__(self, message: str, *, category: str = "network", retry_after: float | None = None):
        super().__init__(message)
        self.category = category
        self.retry_after = retry_after


class FatalError(Exception):
    """A failure that retrying will not fix."""

    def __init__(self, message: str, *, category: str = "fatal"):
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4
    base_seconds: float = 2.0
    max_seconds: float = 120.0
    jitter: bool = True


def backoff_delay(attempt: int, policy: RetryPolicy, rng: random.Random | None = None) -> float:
    """Delay before retry number `attempt` (1-based): base * 2^(attempt-1), capped, with full jitter."""
    delay = min(policy.max_seconds, policy.base_seconds * (2 ** (attempt - 1)))
    if policy.jitter:
        rng = rng or random
        delay = rng.uniform(delay / 2, delay)
    return delay


def retry_call(
    fn: Callable[[], T],
    policy: RetryPolicy,
    *,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    on_retry: Callable[[int, RetryableError, float], None] | None = None,
) -> T:
    """Call `fn` until it succeeds, a FatalError is raised, or attempts run out."""
    attempt = 1
    while True:
        try:
            return fn()
        except RetryableError as exc:
            if attempt >= policy.max_attempts:
                raise
            delay = backoff_delay(attempt, policy, rng)
            if exc.retry_after is not None:
                delay = max(delay, float(exc.retry_after))
            if on_retry:
                on_retry(attempt, exc, delay)
            sleep(delay)
            attempt += 1


class RateLimiter:
    """Spaces calls at least 60/per_minute seconds apart. Thread-safe."""

    def __init__(
        self,
        per_minute: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 60.0 / per_minute
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._next = 0.0

    def acquire(self) -> float:
        """Block until the next slot. Returns the time waited."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self.interval
        wait = start - now
        if wait > 0:
            self._sleep(wait)
        return max(wait, 0.0)
