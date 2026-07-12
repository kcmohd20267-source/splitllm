"""
Self-learning feedback loop for SplitLLM v2.0.

Tracks accept/reject outcomes per model and adjusts confidence scores over
time. The router consults these scores when making future routing decisions,
so the system continuously improves based on real usage.

Implementation: exponential moving average (EMA) per model — simple, online,
no retraining. Each model starts with a neutral score of 0.5 and drifts
toward 1.0 (always good) or 0.0 (always bad) based on feedback.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


@dataclass
class FeedbackEvent:
    """One accept/reject outcome for a (model, query) pair."""
    model_key: str
    query_preview: str
    accepted: bool              # True = user satisfied, False = fallback/error
    timestamp: float
    latency_ms: float = 0.0
    trace_id: str = ""


class FeedbackLoop:
    """
    Online EMA-based per-model confidence tracker.

    Confidence(model) = EMA of recent accept rates, in [0, 1].
    The router multiplies each candidate's raw score by this confidence.
    """

    def __init__(
        self,
        ema_alpha: float = 0.15,           # smoothing factor
        window_size: int = 100,            # recent events to remember
        min_samples: int = 3,              # before this, default to 0.5
    ) -> None:
        self.ema_alpha = float(ema_alpha)
        self.window_size = int(window_size)
        self.min_samples = int(min_samples)
        self._ema: Dict[str, float] = defaultdict(lambda: 0.5)
        self._samples: Dict[str, int] = defaultdict(int)
        self._events: Deque[FeedbackEvent] = deque(maxlen=window_size * 10)
        self._lock = threading.Lock()

    def record(self, model_key: str, query: str, accepted: bool,
               latency_ms: float = 0.0, trace_id: str = "") -> None:
        """Record a feedback event. `accepted` = True if the response was used as-is."""
        with self._lock:
            self._events.append(FeedbackEvent(
                model_key=model_key,
                query_preview=query[:80],
                accepted=accepted,
                timestamp=time.time(),
                latency_ms=latency_ms,
                trace_id=trace_id,
            ))
            self._samples[model_key] += 1
            # EMA update: confidence drifts toward 1.0 (accept) or 0.0 (reject)
            target = 1.0 if accepted else 0.0
            current = self._ema[model_key]
            self._ema[model_key] = current + self.ema_alpha * (target - current)

    def confidence(self, model_key: str) -> float:
        """Current confidence in a model, in [0, 1]. Returns 0.5 if too few samples."""
        with self._lock:
            if self._samples[model_key] < self.min_samples:
                return 0.5
            return self._ema[model_key]

    def all_confidences(self) -> Dict[str, float]:
        with self._lock:
            return {k: self._ema[k] for k in self._samples}

    def recent_events(self, n: int = 20) -> List[FeedbackEvent]:
        with self._lock:
            return list(self._events)[-n:]

    def stats(self) -> Dict[str, float]:
        with self._lock:
            total = len(self._events)
            accepts = sum(1 for e in self._events if e.accepted)
            return {
                "total_feedback_events": total,
                "accept_rate": (accepts / total) if total else 0.0,
                "models_tracked": len(self._samples),
                "avg_confidence": (
                    sum(self._ema.values()) / len(self._ema)
                    if self._ema else 0.5
                ),
            }
