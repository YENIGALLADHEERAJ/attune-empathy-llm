"""Small in-memory sliding-window rate limiter, one window per client key (e.g. IP address)."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from typing import Callable


class RateLimiter:
    def __init__(
        self,
        max_calls: int,
        window_s: float,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
    ) -> None:
        self.max_calls, self.window_s, self._clock, self._max_keys = max_calls, window_s, clock, max_keys
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        """Record a call for `key` and say whether it is within the limit."""
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            self._hits.move_to_end(key)
            while hits and now - hits[0] >= self.window_s:
                hits.popleft()
            while len(self._hits) > self._max_keys:  # bound memory: drop the least recently seen client
                self._hits.popitem(last=False)
            if len(hits) >= self.max_calls:
                return False
            hits.append(now)
            return True

    def tracked_keys(self) -> int:
        return len(self._hits)
