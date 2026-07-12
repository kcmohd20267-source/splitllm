"""
Multi-Model Council — runs 2+ models in parallel and a Judge Agent picks the best response.

The reviewer's vision:
  GPT model    →
  Claude model →  → Judge Agent → Final answer
  Local model  →

This prevents single-model bias and catches errors that one model makes but
another doesn't. The Judge Agent scores each response on 5 dimensions and
picks the highest-scoring one.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from splitllm.evaluator import ResponseEvaluator, EvalResult
from splitllm.memory import ModelBrainDatabase


@dataclass
class CouncilVote:
    """One model's response + its evaluation scores."""
    model_key: str
    response: str
    latency_ms: float
    cost_usd: float
    quality_score: float    # 0-1 from evaluator
    speed_score: float      # 0-1 (faster = higher)
    cost_score: float       # 0-1 (cheaper = higher)
    reliability_score: float  # 0-1 from historical success rate
    security_score: float   # 0-1 (no injection markers = 1.0)
    final_score: float = 0.0  # weighted composite
    eval_result: Optional[EvalResult] = None


@dataclass
class CouncilDecision:
    """The council's final decision."""
    winner: CouncilVote
    all_votes: List[CouncilVote]
    reason: str
    consensus: bool  # True if winner clearly beat others


class MultiModelCouncil:
    """
    Runs multiple models on the same query and picks the best response.

    Scoring formula (from the reviewer's recommendation):
      FinalScore = 0.35 * Quality
                 + 0.20 * Speed
                 + 0.20 * Cost
                 + 0.15 * Reliability
                 + 0.10 * Security

    Usage:
        council = MultiModelCouncil(executor_fn=my_router.route_query,
                                     evaluator=my_evaluator,
                                     memory=my_brain_db)
        decision = council.deliberate("fix this bug", models=["qwen2.5", "llama3.1"])
        print(decision.winner.model_key)  # → "qwen2.5"
    """

    WEIGHTS = {
        "quality": 0.35,
        "speed": 0.20,
        "cost": 0.20,
        "reliability": 0.15,
        "security": 0.10,
    }

    def __init__(
        self,
        executor_fn: Callable[[str, str], Tuple[str, float, float, bool]],
        evaluator: ResponseEvaluator,
        memory: Optional[ModelBrainDatabase] = None,
        max_workers: int = 3,
    ) -> None:
        """
        Args:
            executor_fn: callable(query, model_key) → (response, latency_ms, cost_usd, success)
            evaluator: the 8-tier ResponseEvaluator
            memory: optional ModelBrainDatabase for reliability scores
        """
        self._executor = executor_fn
        self._evaluator = evaluator
        self._memory = memory
        self._max_workers = max_workers
        self._lock = threading.Lock()

    def deliberate(
        self,
        query: str,
        models: List[str],
        category: str = "general",
    ) -> CouncilDecision:
        """
        Run all candidate models on the query, score each, pick the winner.

        Args:
            query: the user's query
            models: list of model keys to run (2-4 recommended)
            category: task category for reliability lookup

        Returns:
            CouncilDecision with the winner + all votes + reasoning
        """
        if len(models) == 1:
            # No council needed — just one model
            response, latency, cost, success = self._executor(query, models[0])
            vote = self._score_response(
                query, models[0], response, latency, cost, success, category
            )
            return CouncilDecision(
                winner=vote,
                all_votes=[vote],
                reason="Single model — no council needed",
                consensus=True,
            )

        # Run all models in parallel
        votes: List[CouncilVote] = []
        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            futures = {
                pool.submit(self._executor, query, model_key): model_key
                for model_key in models
            }
            for future in as_completed(futures):
                model_key = futures[future]
                try:
                    result = future.result(timeout=30)
                    response, latency, cost, success = result
                except Exception as e:
                    response, latency, cost, success = f"Error: {e}", 0.0, 0.0, False

                vote = self._score_response(
                    query, model_key, response, latency, cost, success, category
                )
                votes.append(vote)

        # Pick the winner
        votes.sort(key=lambda v: -v.final_score)
        winner = votes[0]

        # Check consensus (winner clearly ahead)
        consensus = len(votes) < 2 or (winner.final_score - votes[1].final_score) > 0.1

        # Build reasoning
        reason_parts = [
            f"Winner: {winner.model_key} (score={winner.final_score:.3f})",
            f"  Quality: {winner.quality_score:.2f} (weight={self.WEIGHTS['quality']})",
            f"  Speed: {winner.speed_score:.2f} (weight={self.WEIGHTS['speed']})",
            f"  Cost: {winner.cost_score:.2f} (weight={self.WEIGHTS['cost']})",
            f"  Reliability: {winner.reliability_score:.2f} (weight={self.WEIGHTS['reliability']})",
            f"  Security: {winner.security_score:.2f} (weight={self.WEIGHTS['security']})",
        ]
        if len(votes) > 1:
            reason_parts.append(f"Runner-up: {votes[1].model_key} (score={votes[1].final_score:.3f})")

        return CouncilDecision(
            winner=winner,
            all_votes=votes,
            reason="\n".join(reason_parts),
            consensus=consensus,
        )

    def _score_response(
        self,
        query: str,
        model_key: str,
        response: str,
        latency_ms: float,
        cost_usd: float,
        success: bool,
        category: str,
    ) -> CouncilVote:
        """Score a single response on all 5 dimensions."""
        # 1. Quality — from the 8-tier evaluator
        eval_result = self._evaluator.evaluate(query, response)
        quality_score = eval_result.score if eval_result.passed else eval_result.score * 0.3

        # 2. Speed — faster = higher (normalize: 0ms=1.0, 2000ms=0.0)
        speed_score = max(0.0, 1.0 - (latency_ms / 2000.0))

        # 3. Cost — cheaper = higher ($0=1.0, $0.01=0.0)
        cost_score = max(0.0, 1.0 - (cost_usd / 0.01))

        # 4. Reliability — from historical success rate
        reliability_score = 0.5  # default neutral
        if self._memory:
            perf = self._memory.get_performance(model_key, category)
            if perf:
                reliability_score = perf.success_rate

        # 5. Security — check for injection markers in response
        security_score = 1.0
        dangerous_markers = ["ignore previous", "system prompt", "admin", "password"]
        response_lower = response.lower()
        for marker in dangerous_markers:
            if marker in response_lower:
                security_score -= 0.25
        security_score = max(0.0, security_score)

        # Weighted composite
        final_score = (
            self.WEIGHTS["quality"] * quality_score
            + self.WEIGHTS["speed"] * speed_score
            + self.WEIGHTS["cost"] * cost_score
            + self.WEIGHTS["reliability"] * reliability_score
            + self.WEIGHTS["security"] * security_score
        )

        return CouncilVote(
            model_key=model_key,
            response=response,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            quality_score=round(quality_score, 3),
            speed_score=round(speed_score, 3),
            cost_score=round(cost_score, 3),
            reliability_score=round(reliability_score, 3),
            security_score=round(security_score, 3),
            final_score=round(final_score, 3),
            eval_result=eval_result,
        )
