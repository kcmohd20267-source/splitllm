"""
Circuit breaker for SplitLLM.

Protects the remote endpoint — opens after N consecutive failures, blocks
calls for a cooldown, then enters half-open for a probe.
"""
from __future__ import annotations

import threading
import time

class CircuitBreaker:
    """
    #42 — protects the remote endpoint.

    Tracks consecutive remote failures; when the threshold is hit the breaker
    'opens' and blocks all remote calls for a cooldown period. After cooldown
    it enters 'half-open' — one probe call is allowed; if it succeeds the
    breaker closes, if it fails the cooldown restarts.
    """

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(self, failure_threshold: int = 5, cooldown_seconds: float = 60.0) -> None:
        self.failure_threshold = int(failure_threshold)
        self.cooldown = float(cooldown_seconds)
        self._failures = 0
        self._state = self.CLOSED
        self._opened_at = 0.0
        self._lock = threading.Lock()

    def state(self) -> str:
        with self._lock:
            if self._state == self.OPEN:
                if time.time() - self._opened_at >= self.cooldown:
                    self._state = self.HALF_OPEN
            return self._state

    def allow_request(self) -> bool:
        state = self.state()
        return state in (self.CLOSED, self.HALF_OPEN)

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._state = self.CLOSED

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold or self._state == self.HALF_OPEN:
                self._state = self.OPEN
                self._opened_at = time.time()
