"""
Router Brain for SplitLLM v3.0.

The multi-agent analysis pipeline that replaces the single classifier. Each
query flows through 5 specialized agents before a routing decision is made:

  1. Task Understanding Agent  — categorizes the query (code/math/reasoning/creative/chat)
  2. Difficulty Estimator      — scores complexity 0-1 with per-category calibration
  3. Risk Analyzer             — estimates confidence + consequence of a wrong answer
  4. Cost Optimizer            — picks the cheapest model that meets the confidence bar
  5. Model Simulation          — predicts whether each candidate model would succeed

Then the Final Router combines all 5 analyses into one explainable decision.

This is what makes SplitLLM "the most intelligent autonomous model selection
system" instead of "another LLM router."
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from splitllm.models import REGISTRY, ModelInfo


# --------------------------------------------------------------------------- #
# Task categories                                                             #
# --------------------------------------------------------------------------- #

CATEGORIES = {
    "code": {
        "keywords": {"code", "function", "bug", "debug", "regex", "api", "json",
                     "python", "sql", "javascript", "typescript", "c++", "java",
                     "compile", "syntax", "stack", "trace", "error", "exception",
                     "class", "method", "variable", "algorithm", "refactor"},
        "markers": ("def ", "function ", "import ", "console.log", "SELECT ",
                    "print(", "return ", "```", "{}", "();", "=>"),
    },
    "math": {
        "keywords": {"calculate", "solve", "equation", "derivative", "integral",
                     "matrix", "vector", "probability", "theorem", "proof",
                     "algebra", "geometry", "calculus", "statistics"},
        "markers": ("=", "+", "-", "×", "÷", "∑", "∫", "√", "²"),
    },
    "reasoning": {
        "keywords": {"explain", "why", "how", "compare", "analyze", "design",
                     "architect", "trade-off", "tradeoff", "evaluate", "reason",
                     "step-by-step", "step by step", "derive", "prove"},
        "markers": (),
    },
    "creative": {
        "keywords": {"write", "story", "poem", "essay", "creative", "imagine",
                     "narrative", "script", "dialogue", "character"},
        "markers": (),
    },
    "chat": {
        "keywords": {"hi", "hello", "hey", "thanks", "please", "sorry",
                     "goodbye", "how are you", "what's up"},
        "markers": (),
    },
}


@dataclass
class TaskAnalysis:
    """Output of the Task Understanding Agent."""
    category: str               # code | math | reasoning | creative | chat
    category_confidence: float  # 0-1
    detected_keywords: List[str]
    is_code: bool
    is_math: bool
    requires_reasoning: bool
    is_creative: bool
    is_simple_chat: bool

    def summary(self) -> str:
        flags = []
        if self.is_code: flags.append("code")
        if self.is_math: flags.append("math")
        if self.requires_reasoning: flags.append("reasoning")
        if self.is_creative: flags.append("creative")
        if self.is_simple_chat: flags.append("chat")
        return f"{self.category} ({', '.join(flags) or 'general'})"


@dataclass
class DifficultyEstimate:
    """Output of the Difficulty Estimator."""
    score: float                # 0-1 (0 = trivial, 1 = expert-level)
    level: str                  # trivial | easy | medium | hard | expert
    factors: Dict[str, float]   # per-factor breakdown

    def summary(self) -> str:
        return f"{self.level} ({self.score:.2f})"


@dataclass
class RiskAssessment:
    """Output of the Risk Analyzer."""
    confidence_required: float  # 0-1 — how confident the answer needs to be
    consequence_of_error: str   # low | medium | high | critical
    retry_worthwhile: bool      # is a second local attempt worth trying?
    estimated_output_tokens: int

    def summary(self) -> str:
        return f"conf≥{self.confidence_required:.0%}, risk={self.consequence_of_error}"


@dataclass
class ModelPrediction:
    """Output of the Model Simulation for one candidate model."""
    model_key: str
    predicted_success: float    # 0-1 — probability this model handles the query well
    predicted_latency_ms: float
    predicted_cost_usd: float
    meets_confidence_bar: bool
    reason: str


@dataclass
class BrainDecision:
    """The final output of the Router Brain — a fully explainable decision."""
    # The 5 agent outputs
    task: TaskAnalysis
    difficulty: DifficultyEstimate
    risk: RiskAssessment
    predictions: List[ModelPrediction]
    # The final routing decision
    chosen_model: str           # registry key
    chosen_backend: str         # local | remote
    expected_cost_usd: float
    expected_latency_ms: float
    overall_confidence: float
    # Human-readable explanation
    explanation: str
    # Whether to attempt self-verification before returning
    should_verify: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task.summary(),
            "difficulty": self.difficulty.summary(),
            "risk": self.risk.summary(),
            "chosen_model": self.chosen_model,
            "chosen_backend": self.chosen_backend,
            "expected_cost_usd": round(self.expected_cost_usd, 6),
            "expected_latency_ms": round(self.expected_latency_ms, 1),
            "overall_confidence": round(self.overall_confidence, 3),
            "should_verify": self.should_verify,
            "explanation": self.explanation,
            "candidates": [
                {
                    "model": p.model_key,
                    "success_prob": round(p.predicted_success, 3),
                    "meets_bar": p.meets_confidence_bar,
                    "cost": round(p.predicted_cost_usd, 6),
                    "latency_ms": round(p.predicted_latency_ms, 1),
                    "reason": p.reason,
                }
                for p in self.predictions[:5]
            ],
        }


# --------------------------------------------------------------------------- #
# The Router Brain                                                            #
# --------------------------------------------------------------------------- #

class RouterBrain:
    """
    Multi-agent analysis pipeline.

    Usage:
        brain = RouterBrain(bandit=router.bandit, gpu_load=0.4)
        decision = brain.analyze("fix this python multiprocessing bug")
        print(decision.explanation)
    """

    def __init__(
        self,
        bandit: Optional[Any] = None,        # AdaptiveBandit from adaptive.py
        gpu_load: float = 0.0,
        remaining_budget_usd: float = float("inf"),
        user_priority: str = "balanced",      # fast | cheap | quality | balanced
    ) -> None:
        self.bandit = bandit
        self.gpu_load = gpu_load
        self.remaining_budget_usd = remaining_budget_usd
        self.user_priority = user_priority

    # -- Agent 1: Task Understanding -----------------------------------------
    def _understand_task(self, query: str) -> TaskAnalysis:
        q_lower = query.lower()
        scores: Dict[str, float] = {}
        detected: Dict[str, List[str]] = {}

        for cat, spec in CATEGORIES.items():
            kw_hits = [kw for kw in spec["keywords"] if kw in q_lower]
            marker_hits = sum(1 for m in spec["markers"] if m in query)
            score = len(kw_hits) * 0.15 + marker_hits * 0.2
            scores[cat] = score
            detected[cat] = kw_hits

        best_cat = max(scores, key=scores.get) if scores else "chat"
        best_score = scores.get(best_cat, 0.0)
        # If nothing scored, it's general chat
        if best_score < 0.1:
            best_cat = "chat"
            best_score = 0.5

        # Normalize confidence
        total = sum(scores.values()) or 1.0
        confidence = min(1.0, scores[best_cat] / total + 0.3)

        return TaskAnalysis(
            category=best_cat,
            category_confidence=confidence,
            detected_keywords=detected[best_cat],
            is_code=best_cat == "code" or scores.get("code", 0) > 0.3,
            is_math=best_cat == "math" or scores.get("math", 0) > 0.3,
            requires_reasoning=scores.get("reasoning", 0) > 0.2 or best_cat == "reasoning",
            is_creative=best_cat == "creative",
            is_simple_chat=best_cat == "chat",
        )

    # -- Agent 2: Difficulty Estimator ---------------------------------------
    def _estimate_difficulty(self, query: str, task: TaskAnalysis) -> DifficultyEstimate:
        factors: Dict[str, float] = {}
        words = len(query.split())

        # Factor 1: length
        if words > 40: factors["length"] = 0.4
        elif words > 20: factors["length"] = 0.25
        elif words > 10: factors["length"] = 0.1
        else: factors["length"] = 0.0

        # Factor 2: category base difficulty
        cat_base = {"chat": 0.0, "creative": 0.2, "math": 0.5,
                    "reasoning": 0.6, "code": 0.5}.get(task.category, 0.3)
        factors["category"] = cat_base

        # Factor 3: reasoning depth
        reasoning_kw = sum(1 for kw in CATEGORIES["reasoning"]["keywords"]
                           if kw in query.lower())
        factors["reasoning_depth"] = min(0.3, reasoning_kw * 0.1)

        # Factor 4: code complexity
        if task.is_code:
            syntax = len(re.findall(r"[{}[\]()=+\-*/|&<>@]", query))
            factors["code_complexity"] = min(0.3, syntax * 0.03)
        else:
            factors["code_complexity"] = 0.0

        # Factor 5: math complexity
        if task.is_math:
            math_ops = len(re.findall(r"[∑∫√²×÷±≤≥≠]", query))
            factors["math_complexity"] = min(0.2, math_ops * 0.05)
        else:
            factors["math_complexity"] = 0.0

        score = min(1.0, sum(factors.values()))

        if score < 0.1: level = "trivial"
        elif score < 0.3: level = "easy"
        elif score < 0.5: level = "medium"
        elif score < 0.75: level = "hard"
        else: level = "expert"

        return DifficultyEstimate(score=score, level=level, factors=factors)

    # -- Agent 3: Risk Analyzer ----------------------------------------------
    def _analyze_risk(self, task: TaskAnalysis, difficulty: DifficultyEstimate,
                      query: str) -> RiskAssessment:
        # Confidence required scales with difficulty + category
        base_conf = {"chat": 0.5, "creative": 0.6, "reasoning": 0.8,
                     "math": 0.9, "code": 0.85}.get(task.category, 0.7)
        conf_required = min(0.98, base_conf + difficulty.score * 0.15)

        # Consequence of error
        if task.category in ("code", "math") and difficulty.score > 0.5:
            consequence = "high"
        elif task.category == "reasoning" and difficulty.score > 0.6:
            consequence = "medium"
        elif task.is_simple_chat:
            consequence = "low"
        else:
            consequence = "medium"

        # Is a retry worthwhile? Only if difficulty is moderate (not trivial, not expert)
        retry = 0.2 < difficulty.score < 0.7 and consequence in ("medium", "high")

        # Estimated output tokens
        if task.is_simple_chat: out_tokens = 30
        elif task.is_creative: out_tokens = 400
        elif task.requires_reasoning: out_tokens = 300
        elif task.is_code: out_tokens = 250
        else: out_tokens = 150
        out_tokens = int(out_tokens * (1 + difficulty.score))

        return RiskAssessment(
            confidence_required=conf_required,
            consequence_of_error=consequence,
            retry_worthwhile=retry,
            estimated_output_tokens=out_tokens,
        )

    # -- Agent 4 + 5: Cost Optimizer + Model Simulation ----------------------
    def _simulate_models(
        self, task: TaskAnalysis, difficulty: DifficultyEstimate,
        risk: RiskAssessment, query: str,
    ) -> List[ModelPrediction]:
        input_tokens = max(1, int(len(query) / 4))
        predictions: List[ModelPrediction] = []

        for key, model in REGISTRY.items():
            # Predicted success probability — base on capability match + size + history
            success = 0.5  # start neutral

            # Capability match
            if task.is_code and "code" in model.capabilities: success += 0.2
            if task.is_math and "math" in model.capabilities: success += 0.2
            if task.requires_reasoning and "reasoning" in model.capabilities: success += 0.15
            if task.is_creative and "creative" in model.capabilities: success += 0.15
            if task.is_simple_chat and "chat" in model.capabilities: success += 0.2

            # Size vs difficulty — small models fail on hard tasks
            if difficulty.score > 0.6 and model.param_count_b < 4:
                success -= 0.3
            if difficulty.score > 0.8 and model.param_count_b < 20:
                success -= 0.2
            if difficulty.score < 0.2 and model.param_count_b > 30:
                success -= 0.1  # overkill, but still works

            # Adaptive learning — use bandit history if available
            if self.bandit is not None:
                bandit_conf = self.bandit.confidence(key)
                # Blend: 60% heuristic + 40% learned
                success = 0.6 * success + 0.4 * bandit_conf

            success = max(0.05, min(0.99, success))

            # Cost + latency
            cost = model.estimate_cost(input_tokens, risk.estimated_output_tokens)
            latency = model.avg_latency_ms

            # GPU load penalty for local models
            if model.backend == "local" and self.gpu_load > 80:
                latency *= 1.5
                success -= 0.1

            meets_bar = success >= risk.confidence_required

            # Build reason string
            reasons = []
            if task.is_code and "code" in model.capabilities:
                reasons.append("has code capability")
            if difficulty.score > 0.6 and model.param_count_b < 4:
                reasons.append("too small for this difficulty")
            if model.backend == "local":
                reasons.append("$0 cost")
            if self.bandit is not None and self.bandit.confidence(key) > 0.7:
                reasons.append("learned high success rate")
            reason = "; ".join(reasons) if reasons else "neutral"

            predictions.append(ModelPrediction(
                model_key=key,
                predicted_success=success,
                predicted_latency_ms=latency,
                predicted_cost_usd=cost,
                meets_confidence_bar=meets_bar,
                reason=reason,
            ))

        return predictions

    # -- Final Router: combine all 5 agents ----------------------------------
    def _final_decision(
        self, task: TaskAnalysis, difficulty: DifficultyEstimate,
        risk: RiskAssessment, predictions: List[ModelPrediction],
    ) -> Tuple[str, str, float, float, float, bool]:
        """Pick the best model. Returns (key, backend, cost, latency, confidence, verify)."""
        # Filter to models that meet the confidence bar
        qualified = [p for p in predictions if p.meets_confidence_bar]

        if not qualified:
            # No model meets the bar — pick the remote with highest success
            remote = [p for p in predictions if REGISTRY[p.model_key].backend == "remote"]
            if remote:
                best = max(remote, key=lambda p: p.predicted_success)
            else:
                best = max(predictions, key=lambda p: p.predicted_success)
        else:
            # Among qualified, pick based on user priority
            if self.user_priority == "cheap":
                # Cheapest first (local = $0)
                qualified.sort(key=lambda p: (
                    REGISTRY[p.model_key].backend != "local",
                    p.predicted_cost_usd,
                ))
            elif self.user_priority == "fast":
                qualified.sort(key=lambda p: p.predicted_latency_ms)
            elif self.user_priority == "quality":
                qualified.sort(key=lambda p: -p.predicted_success)
            else:  # balanced
                # Score = success - cost_penalty - latency_penalty
                qualified.sort(key=lambda p: -(
                    p.predicted_success
                    - p.predicted_cost_usd * 50
                    - p.predicted_latency_ms / 5000
                ))
            best = qualified[0]

        model = REGISTRY[best.model_key]
        # Should we verify? If local + moderate difficulty + retry worthwhile
        should_verify = (model.backend == "local" and risk.retry_worthwhile
                         and best.predicted_success < 0.85)

        return (best.model_key, model.backend, best.predicted_cost_usd,
                best.predicted_latency_ms, best.predicted_success, should_verify)

    # -- Main entry point ----------------------------------------------------
    def analyze(self, query: str) -> BrainDecision:
        """Run the full 5-agent analysis pipeline on a query."""
        task = self._understand_task(query)
        difficulty = self._estimate_difficulty(query, task)
        risk = self._analyze_risk(task, difficulty, query)
        predictions = self._simulate_models(task, difficulty, risk, query)
        chosen_key, backend, cost, latency, confidence, verify = \
            self._final_decision(task, difficulty, risk, predictions)

        # Build the explanation
        chosen_model = REGISTRY[chosen_key]
        explanation = self._build_explanation(
            query, task, difficulty, risk, chosen_key, confidence, verify,
        )

        return BrainDecision(
            task=task,
            difficulty=difficulty,
            risk=risk,
            predictions=predictions,
            chosen_model=chosen_key,
            chosen_backend=backend,
            expected_cost_usd=cost,
            expected_latency_ms=latency,
            overall_confidence=confidence,
            explanation=explanation,
            should_verify=verify,
        )

    def _build_explanation(
        self, query: str, task: TaskAnalysis, difficulty: DifficultyEstimate,
        risk: RiskAssessment, chosen_key: str, confidence: float, verify: bool,
    ) -> str:
        model = REGISTRY[chosen_key]
        lines = [
            f"TASK: \"{query[:80]}{'...' if len(query) > 80 else ''}\"",
            f"",
            f"Analysis:",
            f"  Category: {task.category} ({task.category_confidence:.0%} confidence)",
            f"  Difficulty: {difficulty.level} ({difficulty.score:.2f})",
            f"  Requires reasoning: {'yes' if task.requires_reasoning else 'no'}",
            f"  Local confidence: {confidence:.0%}",
            f"  Risk if wrong: {risk.consequence_of_error}",
            f"",
            f"Decision:",
            f"  {model.name} {'✅' if confidence >= risk.confidence_required else '⚠'} "
            f"({model.backend})",
        ]

        # Why this model?
        reasons = []
        if task.is_code and "code" in model.capabilities:
            reasons.append("has code capability")
        if model.backend == "local":
            reasons.append("$0 cost")
        if model.param_count_b >= 7 and difficulty.score > 0.4:
            reasons.append(f"large enough ({model.param_count_b}B) for this difficulty")
        if self.bandit is not None and self.bandit.confidence(chosen_key) > 0.7:
            reasons.append("learned high success rate from history")
        if reasons:
            lines.append(f"  Why: {', '.join(reasons)}")

        lines.extend([
            f"  Expected cost: ${self._estimate_cost_display(chosen_key, risk):.4f}",
            f"  Expected latency: {model.avg_latency_ms:.0f}ms",
        ])

        if verify:
            lines.append(f"  Self-verification: YES (will retry locally before escalating)")

        return "\n".join(lines)

    def _estimate_cost_display(self, model_key: str, risk: RiskAssessment) -> float:
        model = REGISTRY[model_key]
        return model.estimate_cost(50, risk.estimated_output_tokens)
