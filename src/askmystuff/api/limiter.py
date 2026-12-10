"""A sliding-window rate limit per key, in memory: one process serves the demo."""

import threading
import time
from collections import deque
from collections.abc import Callable


class RateLimiter:
    """Allows `limit` hits per `window_s` seconds for each key; a refused hit is not counted."""

    def __init__(
        self, limit: int, window_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit = limit
        self.window_s = window_s
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            if len(self._hits) > 10_000:  # forget the keys whose last hit left the window
                self._hits = {k: h for k, h in self._hits.items() if now - h[-1] < self.window_s}
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True
