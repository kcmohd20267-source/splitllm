"""
Telemetry and observability for SplitLLM.

Dead-letter queue captures requests that fail both pipelines.
Trace ID generation for cross-service correlation.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Any, Deque, Dict, List

class DeadLetterQueue:
    """
    #53 — captures requests that fail BOTH local and remote pipelines so
    developers can inspect them offline instead of losing the data silently.
    """

    def __init__(self, max_size: int = 500) -> None:
        self._queue: Deque[Dict[str, Any]] = deque(maxlen=max_size)
        self._lock = threading.Lock()

    def push(self, record: Dict[str, Any]) -> None:
        with self._lock:
            self._queue.append(record)

    def drain(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._queue)
            self._queue.clear()
            return items

    def peek(self, n: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._queue)[-n:]

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)


def gen_trace_id() -> str:
    """Generate a 12-char hex trace ID for cross-service telemetry."""
    return uuid.uuid4().hex[:12]
