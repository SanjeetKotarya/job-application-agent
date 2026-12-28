from __future__ import annotations

import threading
import time
from collections import deque
from math import ceil

PROVIDER_REQUEST_LIMIT = 10
PROVIDER_REQUEST_WINDOW_SECONDS = 60


class RateLimitExceeded(Exception):
    def __init__(self, retry_after_seconds: int) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__("Provider request rate limit exceeded.")


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int, window_seconds: int) -> None:
        if max_requests < 1 or window_seconds < 1:
            raise ValueError("Rate-limit values must be positive.")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._requests.clear()

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            for address, timestamps in tuple(self._requests.items()):
                while timestamps and timestamps[0] <= cutoff:
                    timestamps.popleft()
                if not timestamps:
                    del self._requests[address]

            timestamps = self._requests.setdefault(key, deque())
            if len(timestamps) >= self.max_requests:
                retry_after = max(
                    1,
                    ceil(self.window_seconds - (now - timestamps[0])),
                )
                raise RateLimitExceeded(retry_after)
            timestamps.append(now)
