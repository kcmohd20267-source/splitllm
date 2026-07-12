"""
FastAPI server exposing SplitLLM as a REST API.

Endpoints:
    POST /route         — route a single query
    GET  /health        — liveness + readiness probe
    GET  /analytics     — full metrics dump
    GET  /metrics       — Prometheus-format metrics
    GET  /dead-letters  — peek at the dead-letter queue
    POST /reset         — reset all metrics (dev / demo)

Run:
    splitllm serve
    # or
    uvicorn splitllm.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from splitllm import SplitLLM
from splitllm.config import get_settings
from splitllm.logging import setup_logging


# --------------------------------------------------------------------------- #
# Request / response models (module-level so FastAPI can introspect them)      #
# --------------------------------------------------------------------------- #

class RouteRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=16000,
                       description="The user query to route.")


class RouteResponse(BaseModel):
    response: str
    trace_id: str
    path: str
    complexity: float
    eval_passed: bool
    eval_reasons: List[str]
    latency_ms: float
    timestamp: float


class HealthResponse(BaseModel):
    status: str
    version: str
    classifier_mode: str
    circuit_breaker_state: str
    adaptive_threshold: float
    monthly_budget_usd: float
    uptime_seconds: float


class ResetResponse(BaseModel):
    ok: bool
    message: str


# --------------------------------------------------------------------------- #
# App factory                                                                  #
# --------------------------------------------------------------------------- #

def create_app(router: Optional[SplitLLM] = None) -> FastAPI:
    """
    Build the FastAPI app. If `router` is None, a fresh SplitLLM is built
    from environment settings. Injecting a router makes the app testable.
    """
    settings = get_settings()
    setup_logging(settings.log_level)

    app = FastAPI(
        title="SplitLLM",
        version="1.0.0",
        description="Production-inspired hybrid LLM router — local-first with cloud fallback.",
    )

    if router is None:
        router = SplitLLM(
            fireworks_api_key=settings.fireworks_api_key,
            local_url=settings.local_url,
            local_model=settings.local_model,
            remote_model=settings.remote_model,
            complexity_threshold=settings.complexity_threshold,
            local_timeout=settings.local_timeout,
            remote_timeout=settings.remote_timeout,
            remote_retries=settings.remote_retries,
            remote_backoff=settings.remote_backoff,
            history_size=settings.history_size,
            enable_adaptive_threshold=settings.enable_adaptive_threshold,
            enable_adversarial_guard=settings.enable_adversarial_guard,
            enable_circuit_breaker=settings.enable_circuit_breaker,
            enable_dead_letter_queue=settings.enable_dead_letter_queue,
            monthly_budget_usd=settings.monthly_budget_usd,
        )

    app.state.router = router

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        m = router.export_analytics()
        return HealthResponse(
            status="ok",
            version="1.0.0",
            classifier_mode=router.classifier.mode,
            circuit_breaker_state=router.circuit_breaker.state(),
            adaptive_threshold=router.adaptive_threshold.current(),
            monthly_budget_usd=router.monthly_budget_usd,
            uptime_seconds=m["uptime_seconds"],
        )

    @app.post("/route", response_model=RouteResponse, tags=["routing"])
    def route(req: RouteRequest) -> RouteResponse:
        out, rec = router.route_query(req.query)
        return RouteResponse(
            response=out,
            trace_id=rec.trace_id,
            path=rec.path,
            complexity=rec.complexity,
            eval_passed=rec.eval_passed,
            eval_reasons=rec.eval_reasons,
            latency_ms=rec.latency_ms,
            timestamp=rec.timestamp,
        )

    @app.get("/analytics", tags=["ops"])
    def analytics() -> Dict[str, Any]:
        return router.export_analytics()

    @app.get("/dead-letters", tags=["ops"])
    def dead_letters(limit: int = 50) -> List[Dict[str, Any]]:
        return router.dead_letter_queue.peek(limit)

    @app.get("/metrics", tags=["ops"], response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        """Prometheus-format metrics for scraping."""
        m = router.export_analytics()
        lines = [
            "# HELP splitllm_total_requests Total requests processed.",
            "# TYPE splitllm_total_requests counter",
            f"splitllm_total_requests {m['total_requests']}",
            "# HELP splitllm_routed_local Requests served locally.",
            "# TYPE splitllm_routed_local counter",
            f"splitllm_routed_local {m['routed_local']}",
            "# HELP splitllm_routed_remote Requests served by remote.",
            "# TYPE splitllm_routed_remote counter",
            f"splitllm_routed_remote {m['routed_remote']}",
            "# HELP splitllm_fallback_events Local-eval failures that fell back to remote.",
            "# TYPE splitllm_fallback_events counter",
            f"splitllm_fallback_events {m['fallback_events']}",
            "# HELP splitllm_cost_saved_usd Estimated USD saved by local routing.",
            "# TYPE splitllm_cost_saved_usd gauge",
            f"splitllm_cost_saved_usd {m['estimated_cost_saved_usd']:.6f}",
            "# HELP splitllm_cost_spent_usd Estimated USD spent on remote calls.",
            "# TYPE splitllm_cost_spent_usd gauge",
            f"splitllm_cost_spent_usd {m['estimated_cost_spent_usd']:.6f}",
            "# HELP splitllm_avg_local_latency_ms Average local latency in ms.",
            "# TYPE splitllm_avg_local_latency_ms gauge",
            f"splitllm_avg_local_latency_ms {m['avg_local_latency_ms']:.2f}",
            "# HELP splitllm_avg_remote_latency_ms Average remote latency in ms.",
            "# TYPE splitllm_avg_remote_latency_ms gauge",
            f"splitllm_avg_remote_latency_ms {m['avg_remote_latency_ms']:.2f}",
            "# HELP splitllm_rejected_inputs Inputs rejected by adversarial guard.",
            "# TYPE splitllm_rejected_inputs counter",
            f"splitllm_rejected_inputs {m.get('rejected_inputs', 0)}",
            "# HELP splitllm_dead_letter_count Items in dead-letter queue.",
            "# TYPE splitllm_dead_letter_count gauge",
            f"splitllm_dead_letter_count {m.get('dead_letter_count', 0)}",
            "",
        ]
        return "\n".join(lines)

    @app.post("/reset", response_model=ResetResponse, tags=["ops"])
    def reset() -> ResetResponse:
        """Reset all metrics. Dev/demo only — disable in production via reverse proxy."""
        app.state.router = SplitLLM(
            fireworks_api_key=router.fireworks_key,
            local_url=router.local_url.rsplit("/api/generate", 1)[0],
            local_model=router.local_model,
            remote_model=router.remote_model,
            complexity_threshold=router.complexity_threshold,
        )
        return ResetResponse(ok=True, message="metrics reset")

    return app


# Module-level app instance for `uvicorn splitllm.server:app`
app = create_app()
