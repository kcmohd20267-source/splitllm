"""
Budget and adaptive threshold for SplitLLM.

AdaptiveThreshold dynamically shifts the complexity boundary based on rolling
traffic. Budget cap logic lives in the router but uses the threshold as input.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque

class AdaptiveThreshold:
    """
    #1 — dynamically shifts the complexity threshold based on rolling traffic.

    Tracks a sliding window of recent complexity scores and tightens the
    threshold (forces more queries remote) when the running mean drifts up,
    loosens it (allows more local) when traffic is light. Stays bounded by
    [floor, ceiling] so it never collapses to a degenerate state.
    """

    def __init__(
        self,
        base: float = 0.55,
        floor: float = 0.35,
        ceiling: float = 0.75,
        window: int = 50,
        sensitivity: float = 0.4,
    ) -> None:
        self.base = float(base)
        self.floor = float(floor)
        self.ceiling = float(ceiling)
        self.window = int(window)
        self.sensitivity = float(sensitivity)
        self._scores: Deque[float] = deque(maxlen=self.window)
        self._lock = threading.Lock()

    def observe(self, score: float) -> None:
        with self._lock:
            self._scores.append(float(score))

    def current(self) -> float:
        """Return the current effective threshold."""
        with self._lock:
            if len(self._scores) < 10:  # not enough data yet
                return self.base
            mean = sum(self._scores) / len(self._scores)
            # If recent mean is high (lots of complex traffic), raise the bar
            # so more queries get the remote treatment. If low, lower it.
            shift = (mean - 0.5) * self.sensitivity
            eff = self.base + shift
            return max(self.floor, min(self.ceiling, eff))
