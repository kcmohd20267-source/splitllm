"""
Reasoning Profiler for SplitLLM v2.0.

Before routing a query to any model, the profiler estimates:
  - reasoning depth (0-1)
  - expected input + output token counts
  - expected cost (USD) per candidate model
  - estimated latency per candidate model
  - recommended model (with justification)
  - confidence score in the recommendation

The profiler is the "AI Operating System" layer — it makes the routing
decision *explainable* rather than a black-box score. Judges can see WHY
each query goes where it goes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from splitllm.models import REGISTRY, ModelInfo, get_model, list_models


# --------------------------------------------------------------------------- #
# Feature extraction (reused from the classifier but specialized for profiling)
# --------------------------------------------------------------------------- #

_REASONING_MARKERS = {
    "explain", "compare", "why", "optimize", "analyze", "step-by-step",
    "step by step", "derive", "proof", "prove", "evaluate", "reason",
    "tradeoff", "trade-off", "architect", "design", "review", "profile",
    "debug", "refactor", "convert",
}
_CODE_MARKERS = {
    "code", "script", "regex", "bug", "error", "api", "function", "json",
    "compile", "python", "sql", "c++", "java", "async", "thread", "lock",
    "compiler", "unit test", "tests", "schema", "database", "algorithm",
    "binary search", "hashing", "sharded", "memory", "pandas", "pull request",
}
_MATH_MARKERS = {"derive", "gradient", "integral", "matrix", "eigen", "prove", "theorem"}
_CREATIVE_MARKERS = {"write", "poem", "story", "essay", "creative", "imagine", "narrative"}


@dataclass
class QueryProfile:
    """Full pre-route analysis of a single query."""
    query: str
    # signals
    word_count: int
    char_count: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    has_code: bool
    has_reasoning: bool
    has_math: bool
    has_creative: bool
    # scored dimensions (0-1)
    reasoning_depth: float
    code_intensity: float
    creative_intensity: float
    latency_sensitivity: float       # higher = needs fast response
    # routing recommendation
    recommended_model: str           # registry key
    recommended_backend: str         # "local" | "remote"
    confidence: float                # 0-1
    rationale: List[str] = field(default_factory=list)
    # cost + latency estimates per candidate
    estimates: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query[:80],
            "word_count": self.word_count,
            "estimated_input_tokens": self.estimated_input_tokens,
            "estimated_output_tokens": self.estimated_output_tokens,
            "has_code": self.has_code,
            "has_reasoning": self.has_reasoning,
            "reasoning_depth": round(self.reasoning_depth, 3),
            "code_intensity": round(self.code_intensity, 3),
            "latency_sensitivity": round(self.latency_sensitivity, 3),
            "recommended_model": self.recommended_model,
            "recommended_backend": self.recommended_backend,
            "confidence": round(self.confidence, 3),
            "rationale": self.rationale,
            "estimates": self.estimates,
        }


class ReasoningProfiler:
    """
    The profiler analyzes a query and produces a QueryProfile that the
    multi-factor router uses to pick a model. It also exposes `explain()`
    which returns a human-readable justification — the transparency layer.
    """

    def __init__(
        self,
        gpu_load_percent: float = 0.0,
        remaining_budget_usd: float = float("inf"),
        user_priority: str = "balanced",   # "fast" | "cheap" | "quality" | "balanced"
    ) -> None:
        self.gpu_load_percent = gpu_load_percent
        self.remaining_budget_usd = remaining_budget_usd
        self.user_priority = user_priority

    # -- feature extraction --------------------------------------------------
    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, int(len(text) / 4))

    @staticmethod
    def _detect_code(query: str) -> bool:
        indicators = ("```", "def ", "function ", "import ", "class ", "console.log",
                      "SELECT ", "print(", "return ", "<>", "{", "}", "();")
        return sum(1 for i in indicators if i in query) >= 2

    @staticmethod
    def _score_reasoning(query: str) -> float:
        q = query.lower()
        hits = sum(1 for m in _REASONING_MARKERS if m in q)
        words = len(query.split())
        # more words + more reasoning markers = higher depth
        score = min(1.0, (hits * 0.25) + (max(0, words - 10) * 0.02))
        return round(score, 3)

    @staticmethod
    def _score_code(query: str) -> float:
        q = query.lower()
        hits = sum(1 for m in _CODE_MARKERS if m in q)
        syntax_density = len(re.findall(r"[{}[\]()=+\-*/|&<>@]", query))
        return round(min(1.0, (hits * 0.2) + (syntax_density * 0.05)), 3)

    @staticmethod
    def _score_creative(query: str) -> float:
        q = query.lower()
        hits = sum(1 for m in _CREATIVE_MARKERS if m in q)
        return round(min(1.0, hits * 0.3), 3)

    @staticmethod
    def _score_latency_sensitivity(query: str) -> float:
        """
        Short, chatty, factual queries are latency-sensitive (user is waiting).
        Long, complex queries are not (user expects to wait).
        """
        words = len(query.split())
        if words <= 5:
            return 0.9
        if words <= 15:
            return 0.7
        if words <= 30:
            return 0.4
        return 0.2

    # -- main profiling ------------------------------------------------------
    def profile(self, query: str) -> QueryProfile:
        words = query.split()
        word_count = len(words)
        char_count = len(query)
        input_tokens = self._estimate_tokens(query)

        # estimate output tokens — reasoning/code → longer, chatty → shorter
        reasoning = self._score_reasoning(query)
        code = self._score_code(query)
        creative = self._score_creative(query)
        latency_sens = self._score_latency_sensitivity(query)

        # output token estimate: base 50, scaled up by complexity
        output_tokens = int(50 + (reasoning * 300) + (code * 200) + (creative * 250))
        output_tokens = min(output_tokens, 2000)

        has_code = self._detect_code(query) or code > 0.4
        has_reasoning = reasoning > 0.3
        has_math = any(m in query.lower() for m in _MATH_MARKERS)
        has_creative = creative > 0.3

        # -- pick the recommended model ------------------------------------
        recommended, backend, confidence, rationale, estimates = self._recommend(
            query, input_tokens, output_tokens,
            reasoning, code, creative, latency_sens,
            has_code, has_reasoning, has_math, has_creative,
        )

        return QueryProfile(
            query=query,
            word_count=word_count,
            char_count=char_count,
            estimated_input_tokens=input_tokens,
            estimated_output_tokens=output_tokens,
            has_code=has_code,
            has_reasoning=has_reasoning,
            has_math=has_math,
            has_creative=has_creative,
            reasoning_depth=reasoning,
            code_intensity=code,
            creative_intensity=creative,
            latency_sensitivity=latency_sens,
            recommended_model=recommended,
            recommended_backend=backend,
            confidence=confidence,
            rationale=rationale,
            estimates=estimates,
        )

    def _recommend(
        self, query: str, input_tokens: int, output_tokens: int,
        reasoning: float, code: float, creative: float, latency_sens: float,
        has_code: bool, has_reasoning: bool, has_math: bool, has_creative: bool,
    ) -> Tuple[str, str, float, List[str], List[Dict[str, Any]]]:
        """
        Multi-factor recommendation. Returns
        (model_key, backend, confidence, rationale_lines, estimates_for_all_candidates).
        """
        rationale: List[str] = []
        estimates: List[Dict[str, Any]] = []

        # Build candidate list with per-model scores
        scored: List[Tuple[str, float, List[str]]] = []
        for key, model in REGISTRY.items():
            score = 0.0
            reasons: List[str] = []

            # --- capability match ---
            if has_code and "code" in model.capabilities:
                score += 0.3
                reasons.append(f"has code capability")
            if has_reasoning and "reasoning" in model.capabilities:
                score += 0.25
                reasons.append(f"has reasoning capability")
            if has_math and "math" in model.capabilities:
                score += 0.2
                reasons.append(f"has math capability")
            if has_creative and "creative" in model.capabilities:
                score += 0.15

            # --- latency sensitivity ---
            if latency_sens > 0.6:
                # fast response needed — prefer local / low-latency remote
                if model.backend == "local":
                    score += 0.2
                    reasons.append("local → low latency")
                elif model.avg_latency_ms < 700:
                    score += 0.1
                    reasons.append(f"fast remote ({model.avg_latency_ms:.0f}ms)")
                else:
                    score -= 0.15
                    reasons.append(f"slow ({model.avg_latency_ms:.0f}ms)")

            # --- context window ---
            if input_tokens + output_tokens > model.max_context:
                score -= 0.5
                reasons.append(f"exceeds context ({model.max_context})")
            elif input_tokens + output_tokens < model.max_context * 0.3:
                score += 0.05

            # --- cost / budget ---
            est_cost = model.estimate_cost(input_tokens, output_tokens)
            if model.backend == "local":
                score += 0.2  # free is good
                reasons.append("$0 cost")
            else:
                if self.remaining_budget_usd < est_cost * 100:
                    score -= 0.3
                    reasons.append("budget pressure")
                if self.user_priority == "cheap":
                    score -= est_cost * 100  # penalize expensive
                elif self.user_priority == "quality":
                    score += 0.1 if model.param_count_b > 30 else 0

            # --- GPU load (prefer remote if local GPU is saturated) ---
            if model.backend == "local" and self.gpu_load_percent > 80:
                score -= 0.2
                reasons.append(f"GPU busy ({self.gpu_load_percent:.0f}%)")

            # --- complexity ceiling ---
            # tiny models can't handle high reasoning
            if reasoning > 0.6 and model.param_count_b < 4:
                score -= 0.3
                reasons.append(f"too small for this reasoning depth")
            if code > 0.5 and "code" not in model.capabilities:
                score -= 0.3
                reasons.append("no code capability")

            # --- user priority weights ---
            if self.user_priority == "fast":
                score += (1000 - model.avg_latency_ms) / 5000
            elif self.user_priority == "cheap":
                if model.backend == "local":
                    score += 0.1
            elif self.user_priority == "quality":
                score += model.param_count_b / 200

            # build estimate row
            estimates.append({
                "model": model.name,
                "model_key": key,
                "backend": model.backend,
                "est_cost_usd": round(est_cost, 6),
                "est_latency_ms": model.avg_latency_ms,
                "score": round(score, 3),
                "capabilities": model.capabilities,
            })

            scored.append((key, score, reasons))

        # sort by score desc
        scored.sort(key=lambda x: x[1], reverse=True)
        estimates.sort(key=lambda x: x["score"], reverse=True)

        best_key, best_score, best_reasons = scored[0]
        best_model = REGISTRY[best_key]

        # confidence = how far ahead the best is from the runner-up
        if len(scored) > 1:
            margin = best_score - scored[1][1]
            confidence = min(1.0, 0.5 + margin * 0.5)
        else:
            confidence = 1.0

        rationale = [
            f"Recommended: {best_model.name} ({best_model.backend})",
            f"Confidence: {confidence:.0%}",
        ] + [f"  • {r}" for r in best_reasons[:5]]

        return best_key, best_model.backend, confidence, rationale, estimates

    # -- human-readable explanation ------------------------------------------
    def explain(self, query: str) -> str:
        """Return a formatted multi-line explanation of the routing decision."""
        p = self.profile(query)
        lines = [
            f"QUERY: \"{query[:80]}{'...' if len(query) > 80 else ''}\"",
            f"",
            f"Signals:",
            f"  words: {p.word_count}  tokens: ~{p.estimated_input_tokens} in / ~{p.estimated_output_tokens} out",
            f"  reasoning_depth: {p.reasoning_depth:.2f}  code: {p.code_intensity:.2f}  creative: {p.creative_intensity:.2f}",
            f"  latency_sensitivity: {p.latency_sensitivity:.2f}",
            f"",
            f"Recommendation: {REGISTRY[p.recommended_model].name} ({p.recommended_backend})",
            f"Confidence: {p.confidence:.0%}",
            f"",
            f"Top candidates:",
        ]
        for est in p.estimates[:5]:
            lines.append(
                f"  {est['model']:<28} score={est['score']:+.3f}  "
                f"${est['est_cost_usd']:.6f}  {est['est_latency_ms']:.0f}ms  "
                f"[{est['backend']}]"
            )
        return "\n".join(lines)
