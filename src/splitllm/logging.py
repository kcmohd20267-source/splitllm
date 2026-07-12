"""
Structured logging setup for SplitLLM.

Emits JSON-formatted log lines to stdout by default — easy to ship to
Datadog / Loki / CloudWatch / Elastic. Falls back to plain-text console
logging if `python-json-logger` isn't installed.

Every log line from the router includes the `trace_id` so you can follow a
single request across the classifier → evaluator → backend → response.
"""
from __future__ import annotations

import logging
import sys
from typing import Any

try:
    from pythonjsonlogger import jsonlogger
    _HAS_JSON_LOGGER = True
except ImportError:
    _HAS_JSON_LOGGER = False


_CONFIGURED = False


def setup_logging(level: str = "INFO") -> logging.Logger:
    """
    Configure the root `splitllm` logger. Idempotent — safe to call multiple
    times. Returns the logger instance.
    """
    global _CONFIGURED
    logger = logging.getLogger("splitllm")

    if _CONFIGURED:
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG)

    if _HAS_JSON_LOGGER:
        formatter = jsonlogger.JsonFormatter(
            "%(asctime)s %(name)s %(levelname)s %(message)s %(trace_id)s",
            rename_fields={"asctime": "ts", "levelname": "level", "name": "logger"},
            json_ensure_ascii=False,
        )
    else:
        # Plain-text fallback: still includes trace_id if present.
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )

    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False  # don't double-log via root
    _CONFIGURED = True
    return logger


class TraceLogger:
    """
    Logger wrapper that auto-injects `trace_id` into every record.

    Usage:
        log = TraceLogger(__name__, trace_id="abc123")
        log.info("routing decision", path="local", complexity=0.23)
    """

    def __init__(self, name: str, trace_id: str = "") -> None:
        self._logger = logging.getLogger(name)
        self._trace_id = trace_id

    def _emit(self, level: str, msg: str, **fields: Any) -> None:
        extra = {"trace_id": self._trace_id}
        extra.update(fields)
        getattr(self._logger, level)(msg, extra=extra)

    def debug(self, msg: str, **fields: Any) -> None:
        self._emit("debug", msg, **fields)

    def info(self, msg: str, **fields: Any) -> None:
        self._emit("info", msg, **fields)

    def warning(self, msg: str, **fields: Any) -> None:
        self._emit("warning", msg, **fields)

    def error(self, msg: str, **fields: Any) -> None:
        self._emit("error", msg, **fields)

    def exception(self, msg: str, **fields: Any) -> None:
        self._emit("exception", msg, **fields)

    def with_trace(self, trace_id: str) -> "TraceLogger":
        return TraceLogger(self._logger.name, trace_id)
