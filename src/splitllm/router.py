"""
SplitLLM v2.0 — AI Operating System for LLMs.

The orchestrator that ties together the classifier, evaluator, profiler,
feedback loop, and infrastructure modules. This module is intentionally slim —
each concern lives in its own focused module:

  classifier.py   — complexity scoring (LogReg + heuristic fallback)
  evaluator.py    — 8-tier response quality guardrail
  breaker.py      — circuit breaker for remote endpoint protection
  budget.py       — adaptive threshold based on rolling traffic
  telemetry.py    — dead-letter queue + trace ID generation
  models.py       — multi-model registry with cost/capability metadata
  profiler.py     — reasoning profiler (pre-route analysis)
  feedback.py     — self-learning EMA feedback loop
  amd_rocm.py     — AMD ROCm GPU detection + benchmarking
  router.py       — this file: the SplitLLM orchestrator
"""
from __future__ import annotations

import os
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import requests

from splitllm.classifier import ComplexityClassifier
from splitllm.evaluator import ResponseEvaluator
from splitllm.breaker import CircuitBreaker
from splitllm.budget import AdaptiveThreshold
from splitllm.telemetry import DeadLetterQueue, gen_trace_id

# v3.0 — Router Brain, Verifier Agent, Adaptive Learning
from splitllm.brain import RouterBrain, BrainDecision
from splitllm.verifier import VerifierAgent, VerificationResult
from splitllm.adaptive import AdaptiveBandit
from splitllm.models import REGISTRY

@dataclass
class QueryRecord:
    query: str
    complexity: float
    path: str  # "local" | "remote" | "fallback" | "rejected" | "circuit_open" | "budget_exceeded"
    eval_passed: bool
    eval_reasons: List[str]
    latency_ms: float
    response_preview: str
    timestamp: float
    trace_id: str = ""
    # v2.0 — multi-model orchestration + profiler
    model_used: str = ""               # registry key of the model that produced the response
    recommended_model: str = ""        # profiler's recommendation
    confidence: float = 0.0            # profiler confidence
    reasoning_depth: float = 0.0
    estimated_cost_usd: float = 0.0
    profile: Optional[Any] = None      # full QueryProfile (avoid hard import)

class AdversarialInputRejector:
    """
    #15 — lightweight prompt-injection / malformed-input guard.

    Runs before the complexity classifier. Returns (allowed, reason). When
    disallowed, the router short-circuits to a safe canned response instead of
    forwarding the payload to any model.
    """

    _INJECTION_MARKERS = (
        "ignore previous instructions",
        "ignore all previous",
        "you are now",
        "system:",
        "### system",
        "<|im_start|>",
        "forget your rules",
        "override your",
        "reveal your system prompt",
        "jailbreak",
    )
    _MAX_LEN = 16_000  # chars — anything bigger is almost certainly a misuse

    def __init__(self, max_length: int = _MAX_LEN) -> None:
        self.max_length = int(max_length)

    def check(self, query: str) -> Tuple[bool, str]:
        if not query or not query.strip():
            return False, "empty input"
        if len(query) > self.max_length:
            return False, f"input exceeds {self.max_length} chars"
        q_lower = query.lower()
        for marker in self._INJECTION_MARKERS:
            if marker in q_lower:
                return False, f"prompt-injection marker detected: '{marker}'"
        # Detect control-character flooding (e.g. \x00 payloads).
        ctrl_count = sum(1 for c in query if ord(c) < 0x20 and c not in "\n\r\t")
        if ctrl_count > 5:
            return False, f"excessive control characters ({ctrl_count})"
        return True, ""

class SplitLLM:
    """
    Routes queries to a local (Ollama-compatible) model or a remote (Fireworks)
    model based on learned complexity, with a multi-tier local-quality fallback.
    """

    DEFAULT_LOCAL_MODEL = "llama3-128b"
    DEFAULT_REMOTE_MODEL = "deepseek-v4-pro-local"  # also local — 0 tokens
    REMOTE_COST_PER_1K = 0.0  # ALL models are local — 0 cost

    def __init__(
        self,
        fireworks_api_key: Optional[str] = None,
        local_url: str = "http://localhost:11434",
        local_model: str = DEFAULT_LOCAL_MODEL,
        remote_model: str = DEFAULT_REMOTE_MODEL,
        complexity_threshold: float = 0.55,
        classifier: Optional[ComplexityClassifier] = None,
        evaluator: Optional[ResponseEvaluator] = None,
        local_timeout: float = 12.0,
        remote_timeout: float = 30.0,
        remote_retries: int = 2,
        remote_backoff: float = 0.8,
        history_size: int = 200,
        on_route: Optional[Callable[[QueryRecord], None]] = None,
        # infrastructure params
        enable_adaptive_threshold: bool = True,
        enable_adversarial_guard: bool = True,
        enable_circuit_breaker: bool = True,
        enable_dead_letter_queue: bool = True,
        monthly_budget_usd: float = 0.0,  # 0 = unlimited
        # v2.0 — AI Operating System params
        enable_profiler: bool = True,
        enable_feedback: bool = True,
        enable_gpu_monitor: bool = True,
        user_priority: str = "balanced",   # "fast" | "cheap" | "quality" | "balanced"
    ) -> None:
        self.fireworks_key = fireworks_api_key or os.environ.get("FIREWORKS_API_KEY", "")
        self.fireworks_url = "https://api.fireworks.ai/inference/v1/chat/completions"
        self.local_url = f"{local_url.rstrip('/')}/api/generate"
        self.local_model = local_model
        self.remote_model = remote_model
        self.complexity_threshold = complexity_threshold
        self.classifier = classifier or ComplexityClassifier()
        self.evaluator = evaluator or ResponseEvaluator()
        self.local_timeout = local_timeout
        self.remote_timeout = remote_timeout
        self.remote_retries = remote_retries
        self.remote_backoff = remote_backoff
        self.history_size = history_size
        self.on_route = on_route
        # infrastructure modules
        self.enable_adaptive_threshold = bool(enable_adaptive_threshold)
        self.enable_adversarial_guard = bool(enable_adversarial_guard)
        self.enable_circuit_breaker = bool(enable_circuit_breaker)
        self.enable_dead_letter_queue = bool(enable_dead_letter_queue)
        self.monthly_budget_usd = float(monthly_budget_usd)
        self.adaptive_threshold = AdaptiveThreshold(base=complexity_threshold)
        self.adversarial_guard = AdversarialInputRejector()
        self.circuit_breaker = CircuitBreaker()
        self.dead_letter_queue = DeadLetterQueue()
        # v2.0 modules
        self.enable_profiler = bool(enable_profiler)
        self.enable_feedback = bool(enable_feedback)
        self.enable_gpu_monitor = bool(enable_gpu_monitor)
        self.user_priority = user_priority
        self.feedback = None
        self.gpu_manager = None
        self.profiler = None
        if self.enable_feedback:
            from splitllm.feedback import FeedbackLoop
            self.feedback = FeedbackLoop()
        if self.enable_gpu_monitor:
            try:
                from splitllm.amd_rocm import get_gpu_manager
                self.gpu_manager = get_gpu_manager()
            except Exception:
                self.gpu_manager = None
        if self.enable_profiler:
            from splitllm.profiler import ReasoningProfiler
            gpu_load = self.gpu_manager.aggregate_utilization() if self.gpu_manager else 0.0
            self.profiler = ReasoningProfiler(
                gpu_load_percent=gpu_load,
                remaining_budget_usd=self.monthly_budget_usd if self.monthly_budget_usd > 0 else float("inf"),
                user_priority=user_priority,
            )
        # v3.0 — Router Brain, Verifier Agent, Adaptive Bandit
        self.brain: Optional[RouterBrain] = None
        self.verifier: Optional[VerifierAgent] = None
        self.bandit: Optional[AdaptiveBandit] = None
        try:
            self.bandit = AdaptiveBandit()
            gpu_load = self.gpu_manager.aggregate_utilization() if self.gpu_manager else 0.0
            self.brain = RouterBrain(
                bandit=self.bandit,
                gpu_load=gpu_load,
                remaining_budget_usd=self.monthly_budget_usd if self.monthly_budget_usd > 0 else float("inf"),
                user_priority=user_priority,
            )
            self.verifier = VerifierAgent(max_retries=1)
        except Exception:
            pass  # graceful fallback — brain is optional
        # #47 — persistent HTTP session for connection pooling
        self._http_session: Optional[requests.Session] = None
        if requests is not None:
            try:
                self._http_session = requests.Session()
                adapter = requests.adapters.HTTPAdapter(
                    pool_connections=10, pool_maxsize=20, max_retries=0)
                self._http_session.mount("http://", adapter)
                self._http_session.mount("https://", adapter)
            except Exception:
                self._http_session = None

        self._lock = threading.Lock()
        self._metrics: Dict[str, Any] = {
            "total_requests": 0,
            "routed_local": 0,
            "routed_remote": 0,
            "fallback_events": 0,
            "eval_passes": 0,
            "eval_failures": 0,
            "tokens_saved": 0,
            "tokens_spent": 0,
            "estimated_cost_saved_usd": 0.0,
            "estimated_cost_spent_usd": 0.0,
            "local_latency_ms_total": 0.0,
            "remote_latency_ms_total": 0.0,
            "local_calls": 0,
            "remote_calls": 0,
            # infrastructure metrics
            "rejected_inputs": 0,
            "circuit_open_events": 0,
            "budget_exceeded_events": 0,
            "dead_letter_count": 0,
            # v2.0 metrics
            "feedback_accept_rate": 0.0,
            "avg_confidence": 0.0,
            "models_used": {},
            "started_at": time.time(),
        }
        self._history: Deque[QueryRecord] = deque(maxlen=history_size)

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _estimate_tokens(text: str) -> int:
        if not text:
            return 0
        return max(1, int(len(text) / 4))

    @staticmethod
    def _preview(text: str, n: int = 240) -> str:
        t = (text or "").strip().replace("\n", " ")
        return t[:n] + ("…" if len(t) > n else "")

    # -- backends ------------------------------------------------------------
    def _execute_local_request(self, prompt: str) -> Tuple[str, float]:
        payload = {"model": self.local_model, "prompt": prompt, "stream": False}
        sess = self._http_session or requests
        t0 = time.perf_counter()
        try:
            r = sess.post(self.local_url, json=payload, timeout=self.local_timeout)
            latency = (time.perf_counter() - t0) * 1000.0
            if r.status_code == 200:
                return r.json().get("response", "").strip(), latency
        except requests.exceptions.RequestException:
            latency = (time.perf_counter() - t0) * 1000.0
            return "", latency
        return "", (time.perf_counter() - t0) * 1000.0

    def _execute_remote_request(self, prompt: str) -> Tuple[str, float, bool]:
        """
        Returns (response, latency_ms, success).
        success=False signals the caller to record a circuit-breaker failure.
        #41 — exponential backoff with full jitter; #42 — circuit breaker; #47 — session pool.
        """
        if not self.fireworks_key:
            return "Configuration Error: Missing Fireworks API Key.", 0.0, False
        # #42 — circuit breaker check
        if self.enable_circuit_breaker and not self.circuit_breaker.allow_request():
            return ("Service temporarily unavailable (circuit open). "
                    "Retry in a few seconds.", 0.0, False)
        headers = {"Authorization": f"Bearer {self.fireworks_key}",
                   "Content-Type": "application/json"}
        payload = {"model": self.remote_model,
                   "messages": [{"role": "user", "content": prompt}]}
        sess = self._http_session or requests
        last_err = ""
        t0 = time.perf_counter()
        for attempt in range(self.remote_retries + 1):
            try:
                r = sess.post(self.fireworks_url, headers=headers,
                              json=payload, timeout=self.remote_timeout)
                latency = (time.perf_counter() - t0) * 1000.0
                if r.status_code == 200:
                    out = r.json()["choices"][0]["message"]["content"].strip()
                    if self.enable_circuit_breaker:
                        self.circuit_breaker.record_success()
                    return out, latency, True
                last_err = f"Remote API Error: HTTP {r.status_code}"
            except requests.exceptions.RequestException as e:
                last_err = f"Remote Connection Failed: {e}"
            if attempt < self.remote_retries:
                # #41 — exponential backoff with full jitter
                import random
                base = self.remote_backoff * (2 ** attempt)
                sleep = random.uniform(0, base)
                time.sleep(sleep)
        latency = (time.perf_counter() - t0) * 1000.0
        if self.enable_circuit_breaker:
            self.circuit_breaker.record_failure()
        return last_err or "Remote request failed.", latency, False

    @staticmethod
    def _gen_trace_id() -> str:
        """#76 — short unique trace ID for cross-service telemetry."""
        return gen_trace_id()

    def _budget_exceeded(self) -> bool:
        """#73 — returns True if monthly spend cap has been hit."""
        if self.monthly_budget_usd <= 0:
            return False
        with self._lock:
            return self._metrics["estimated_cost_spent_usd"] >= self.monthly_budget_usd

    # -- routing -------------------------------------------------------------
    def route_query(self, user_query: str) -> Tuple[str, QueryRecord]:
        trace_id = self._gen_trace_id()
        with self._lock:
            self._metrics["total_requests"] += 1

        # #15 — adversarial input guard (runs BEFORE classification)
        if self.enable_adversarial_guard:
            allowed, reason = self.adversarial_guard.check(user_query)
            if not allowed:
                with self._lock:
                    self._metrics["rejected_inputs"] += 1
                out = f"[REJECTED by adversarial guard] {reason}"
                record = QueryRecord(
                    query=user_query, complexity=0.0, path="rejected",
                    eval_passed=False, eval_reasons=[reason], latency_ms=0.0,
                    response_preview=self._preview(out), timestamp=time.time(),
                    trace_id=trace_id,
                )
                with self._lock:
                    self._history.append(record)
                return out, record

        complexity = self.classifier.analyze_complexity(user_query)
        input_tokens = self._estimate_tokens(user_query)

        # v2.0 — Reasoning Profiler runs before the routing decision
        query_profile = None
        recommended_model_key = ""
        recommended_backend = ""
        confidence = 0.0
        reasoning_depth = 0.0
        if self.profiler is not None:
            # refresh GPU load + budget before profiling
            if self.gpu_manager:
                self.profiler.gpu_load_percent = self.gpu_manager.aggregate_utilization()
            self.profiler.remaining_budget_usd = (
                self.monthly_budget_usd - self._metrics["estimated_cost_spent_usd"]
                if self.monthly_budget_usd > 0 else float("inf")
            )
            query_profile = self.profiler.profile(user_query)
            recommended_model_key = query_profile.recommended_model
            recommended_backend = query_profile.recommended_backend
            confidence = query_profile.confidence
            reasoning_depth = query_profile.reasoning_depth

        # #1 — adaptive threshold (falls back to static if disabled or cold)
        if self.enable_adaptive_threshold:
            threshold = self.adaptive_threshold.current()
            self.adaptive_threshold.observe(complexity)
        else:
            threshold = self.complexity_threshold

        # v2.0 — the profiler's recommended backend overrides the simple
        # complexity-threshold decision when available. Local models that the
        # profiler recommends get tried first; remote recommendations bypass
        # the local attempt entirely.
        if self.profiler is not None and recommended_backend:
            use_local_first = (recommended_backend == "local")
        else:
            use_local_first = (complexity < threshold)

        path = "remote"
        eval_passed = True
        eval_reasons: List[str] = []
        latency_ms = 0.0
        model_used = ""
        est_cost = 0.0

        # #73 — monthly budget cap (checked before any remote spend)
        budget_hit = self._budget_exceeded()

        if use_local_first:
            local_out, local_lat = self._execute_local_request(user_query)
            latency_ms = local_lat
            with self._lock:
                self._metrics["local_calls"] += 1
                self._metrics["local_latency_ms_total"] += local_lat

            ev = self.evaluator.evaluate(user_query, local_out)
            eval_passed = ev.passed
            eval_reasons = ev.reasons

            if ev.passed:
                path = "local"
                out = local_out
                model_used = recommended_model_key or self.local_model
                output_tokens = self._estimate_tokens(out)
                saved = input_tokens + output_tokens
                with self._lock:
                    self._metrics["routed_local"] += 1
                    self._metrics["eval_passes"] += 1
                    self._metrics["tokens_saved"] += saved
                    self._metrics["estimated_cost_saved_usd"] += (saved / 1000.0) * self.REMOTE_COST_PER_1K
                    self._metrics["models_used"][model_used] = \
                        self._metrics["models_used"].get(model_used, 0) + 1
            elif budget_hit:
                # eval failed AND budget exhausted → dead-letter, no remote call
                path = "budget_exceeded"
                out = "[Budget cap exceeded — request not forwarded to remote.]"
                with self._lock:
                    self._metrics["fallback_events"] += 1
                    self._metrics["eval_failures"] += 1
                    self._metrics["budget_exceeded_events"] += 1
                if self.enable_dead_letter_queue:
                    self.dead_letter_queue.push({
                        "trace_id": trace_id, "query": user_query,
                        "reason": "eval_fail + budget_exceeded",
                        "local_output_preview": self._preview(local_out, 120),
                        "eval_reasons": eval_reasons,
                        "timestamp": time.time(),
                    })
                    with self._lock:
                        self._metrics["dead_letter_count"] = len(self.dead_letter_queue)
            else:
                # emergency fallback to remote
                path = "fallback"
                with self._lock:
                    self._metrics["fallback_events"] += 1
                    self._metrics["eval_failures"] += 1
                out, remote_lat, remote_ok = self._execute_remote_request(user_query)
                latency_ms = local_lat + remote_lat  # total wall time
                model_used = "fireworks-llama70b"  # default remote fallback
                spent = input_tokens + self._estimate_tokens(out)
                est_cost = (spent / 1000.0) * self.REMOTE_COST_PER_1K
                with self._lock:
                    self._metrics["remote_calls"] += 1
                    self._metrics["remote_latency_ms_total"] += remote_lat
                    self._metrics["routed_remote"] += 1
                    self._metrics["tokens_spent"] += spent
                    self._metrics["estimated_cost_spent_usd"] += est_cost
                    self._metrics["models_used"][model_used] = \
                        self._metrics["models_used"].get(model_used, 0) + 1
                # #53 — dead-letter if remote ALSO failed
                if not remote_ok and self.enable_dead_letter_queue:
                    self.dead_letter_queue.push({
                        "trace_id": trace_id, "query": user_query,
                        "reason": "local_eval_fail + remote_fail",
                        "local_output_preview": self._preview(local_out, 120),
                        "remote_output_preview": self._preview(out, 120),
                        "eval_reasons": eval_reasons,
                        "timestamp": time.time(),
                    })
                    with self._lock:
                        self._metrics["dead_letter_count"] = len(self.dead_letter_queue)
        else:
            if budget_hit:
                path = "budget_exceeded"
                out = "[Budget cap exceeded — request not forwarded to remote.]"
                with self._lock:
                    self._metrics["budget_exceeded_events"] += 1
            else:
                out, remote_lat, remote_ok = self._execute_remote_request(user_query)
                latency_ms = remote_lat
                model_used = recommended_model_key or "fireworks-llama70b"
                spent = input_tokens + self._estimate_tokens(out)
                est_cost = (spent / 1000.0) * self.REMOTE_COST_PER_1K
                with self._lock:
                    self._metrics["remote_calls"] += 1
                    self._metrics["remote_latency_ms_total"] += remote_lat
                    self._metrics["routed_remote"] += 1
                    self._metrics["tokens_spent"] += spent
                    self._metrics["estimated_cost_spent_usd"] += est_cost
                    self._metrics["models_used"][model_used] = \
                        self._metrics["models_used"].get(model_used, 0) + 1
                # #42 — track circuit-open events
                if self.enable_circuit_breaker and self.circuit_breaker.state() == CircuitBreaker.OPEN:
                    with self._lock:
                        self._metrics["circuit_open_events"] += 1

        # v2.0 — record feedback automatically: eval_pass = accept, eval_fail = reject
        if self.feedback is not None and model_used:
            self.feedback.record(
                model_key=model_used, query=user_query,
                accepted=eval_passed and path in ("local", "remote"),
                latency_ms=latency_ms, trace_id=trace_id,
            )
            with self._lock:
                fb_stats = self.feedback.stats()
                self._metrics["feedback_accept_rate"] = fb_stats["accept_rate"]
                self._metrics["avg_confidence"] = fb_stats["avg_confidence"]

        record = QueryRecord(
            query=user_query,
            complexity=complexity,
            path=path,
            eval_passed=eval_passed,
            eval_reasons=eval_reasons,
            latency_ms=latency_ms,
            response_preview=self._preview(out),
            timestamp=time.time(),
            trace_id=trace_id,
            model_used=model_used,
            recommended_model=recommended_model_key,
            confidence=confidence,
            reasoning_depth=reasoning_depth,
            estimated_cost_usd=est_cost,
            profile=query_profile,
        )
        with self._lock:
            self._history.append(record)
        if self.on_route:
            try:
                self.on_route(record)
            except Exception:
                pass
        return out, record

    # -- v2.0 public API -----------------------------------------------------
    def profile_query(self, query: str):
        """Run the Reasoning Profiler on a query without routing. Returns QueryProfile."""
        if self.profiler is None:
            raise RuntimeError("profiler is disabled — enable_profiler=True")
        return self.profiler.profile(query)

    def explain_routing(self, query: str) -> str:
        """Return a human-readable explanation of the routing decision."""
        if self.profiler is None:
            return "Profiler disabled."
        return self.profiler.explain(query)

    # -- v3.0 — Router Brain API --------------------------------------------
    def analyze_query(self, query: str) -> BrainDecision:
        """
        Run the full 5-agent Router Brain analysis on a query.
        Returns a BrainDecision with task category, difficulty, risk,
        model predictions, and a human-readable explanation.
        """
        if self.brain is None:
            raise RuntimeError("brain is not initialized")
        # Refresh GPU load + budget before analysis
        if self.gpu_manager:
            self.brain.gpu_load = self.gpu_manager.aggregate_utilization()
        self.brain.remaining_budget_usd = (
            self.monthly_budget_usd - self._metrics["estimated_cost_spent_usd"]
            if self.monthly_budget_usd > 0 else float("inf")
        )
        return self.brain.analyze(query)

    def brain_route_query(self, user_query: str) -> Tuple[str, QueryRecord]:
        """
        Route a query using the v3.0 Router Brain (5-agent pipeline).

        This is the intelligent autonomous model selection system:
          1. Task Understanding Agent categorizes the query
          2. Difficulty Estimator scores complexity
          3. Risk Analyzer sets the confidence bar
          4. Cost Optimizer picks the cheapest qualified model
          5. Model Simulation predicts success per candidate
          → Final Router combines all 5 into one explainable decision

        If the chosen model is local and confidence is moderate, the Verifier
        Agent runs the 8-tier evaluator + optional retry before escalating.

        After every route, the Adaptive Bandit (Thompson Sampling) updates
        per-model per-category success rates — the router learns over time.
        """
        trace_id = gen_trace_id()
        with self._lock:
            self._metrics["total_requests"] += 1

        # Adversarial guard still runs first
        if self.enable_adversarial_guard:
            allowed, reason = self.adversarial_guard.check(user_query)
            if not allowed:
                with self._lock:
                    self._metrics["rejected_inputs"] += 1
                out = f"[REJECTED by adversarial guard] {reason}"
                record = QueryRecord(
                    query=user_query, complexity=0.0, path="rejected",
                    eval_passed=False, eval_reasons=[reason], latency_ms=0.0,
                    response_preview=self._preview(out), timestamp=time.time(),
                    trace_id=trace_id,
                )
                with self._lock:
                    self._history.append(record)
                return out, record

        # Run the Router Brain
        decision = self.analyze_query(user_query)
        chosen_model = REGISTRY.get(decision.chosen_model)
        if chosen_model is None:
            # Fallback to old path if model not in registry
            return self.route_query(user_query)

        # Execute the chosen model
        if chosen_model.backend == "local":
            local_out, local_lat = self._execute_local_request(user_query)
            latency_ms = local_lat
            with self._lock:
                self._metrics["local_calls"] += 1
                self._metrics["local_latency_ms_total"] += local_lat

            # Self-Verification step
            if self.verifier is not None and decision.should_verify:
                def retry_fn():
                    return self._execute_local_request(user_query)[0]
                ver_result = self.verifier.verify(
                    user_query, local_out, self.evaluator,
                    confidence=decision.overall_confidence, retry_fn=retry_fn,
                )
                if ver_result.escalated:
                    # Verifier says escalate to remote
                    path = "fallback"
                    out, remote_lat, remote_ok = self._execute_remote_request(user_query)
                    latency_ms += remote_lat
                    model_used = "fireworks-llama70b"
                    # Record failure for the local model in the bandit
                    if self.bandit is not None:
                        self.bandit.record(decision.chosen_model, decision.task.category, success=False)
                else:
                    path = "local"
                    out = local_out
                    model_used = decision.chosen_model
                    if self.bandit is not None:
                        self.bandit.record(decision.chosen_model, decision.task.category, success=True)
            else:
                # No verification needed — accept local response
                ev = self.evaluator.evaluate(user_query, local_out)
                path = "local" if ev.passed else "fallback"
                if ev.passed:
                    out = local_out
                    model_used = decision.chosen_model
                    if self.bandit is not None:
                        self.bandit.record(decision.chosen_model, decision.task.category, success=True)
                else:
                    # Eval failed → fallback to remote
                    out, remote_lat, remote_ok = self._execute_remote_request(user_query)
                    latency_ms += remote_lat
                    model_used = "fireworks-llama70b"
                    if self.bandit is not None:
                        self.bandit.record(decision.chosen_model, decision.task.category, success=False)
        else:
            # Remote model chosen directly
            out, remote_lat, remote_ok = self._execute_remote_request(user_query)
            latency_ms = remote_lat
            path = "remote"
            model_used = decision.chosen_model
            if self.bandit is not None and remote_ok:
                self.bandit.record(decision.chosen_model, decision.task.category, success=True)

        # Update metrics
        input_tokens = self._estimate_tokens(user_query)
        spent = input_tokens + self._estimate_tokens(out)
        est_cost = decision.expected_cost_usd if path == "local" else \
                   (spent / 1000.0) * self.REMOTE_COST_PER_1K
        with self._lock:
            if path == "local":
                self._metrics["routed_local"] += 1
                self._metrics["eval_passes"] += 1
                self._metrics["tokens_saved"] += spent
                self._metrics["estimated_cost_saved_usd"] += (spent / 1000.0) * self.REMOTE_COST_PER_1K
            else:
                self._metrics["routed_remote"] += 1
                if path == "fallback":
                    self._metrics["fallback_events"] += 1
                    self._metrics["eval_failures"] += 1
                self._metrics["remote_calls"] += 1
                self._metrics["remote_latency_ms_total"] += latency_ms
                self._metrics["tokens_spent"] += spent
                self._metrics["estimated_cost_spent_usd"] += est_cost
            self._metrics["models_used"][model_used] = \
                self._metrics["models_used"].get(model_used, 0) + 1

        record = QueryRecord(
            query=user_query,
            complexity=decision.difficulty.score,
            path=path,
            eval_passed=(path in ("local", "remote")),
            eval_reasons=[],
            latency_ms=latency_ms,
            response_preview=self._preview(out),
            timestamp=time.time(),
            trace_id=trace_id,
            model_used=model_used,
            recommended_model=decision.chosen_model,
            confidence=decision.overall_confidence,
            reasoning_depth=decision.difficulty.score,
            estimated_cost_usd=est_cost,
        )
        with self._lock:
            self._history.append(record)
        if self.on_route:
            try:
                self.on_route(record)
            except Exception:
                pass
        return out, record

    def record_feedback(self, model_key: str, query: str, accepted: bool,
                        latency_ms: float = 0.0, trace_id: str = "") -> None:
        """Manually record feedback (complements the automatic eval-based feedback)."""
        if self.feedback is not None:
            self.feedback.record(model_key, query, accepted, latency_ms, trace_id)

    def gpu_summary(self) -> Dict[str, Any]:
        """Return AMD GPU status for the dashboard."""
        if self.gpu_manager is None:
            return {"backend": "disabled", "has_amd_gpu": False, "gpu_count": 0,
                    "avg_gpu_util_percent": 0.0, "avg_vram_percent": 0.0}
        return self.gpu_manager.summary()

    def benchmark(self, samples: int = 5):
        """Run the CPU-vs-AMD-GPU benchmark."""
        from splitllm.amd_rocm import run_benchmark
        return run_benchmark(samples=samples)

    # -- analytics -----------------------------------------------------------
    def history(self) -> List[QueryRecord]:
        with self._lock:
            return list(self._history)

    def export_analytics(self) -> Dict[str, Any]:
        with self._lock:
            m = dict(self._metrics)
            derived = {
                "local_share": (m["routed_local"] / m["total_requests"])
                    if m["total_requests"] else 0.0,
                "remote_share": (m["routed_remote"] / m["total_requests"])
                    if m["total_requests"] else 0.0,
                "fallback_rate": (m["fallback_events"] / m["total_requests"])
                    if m["total_requests"] else 0.0,
                "avg_local_latency_ms": (m["local_latency_ms_total"] / m["local_calls"])
                    if m["local_calls"] else 0.0,
                "avg_remote_latency_ms": (m["remote_latency_ms_total"] / m["remote_calls"])
                    if m["remote_calls"] else 0.0,
                "uptime_seconds": time.time() - m["started_at"],
            }
            return {**m, **derived}
