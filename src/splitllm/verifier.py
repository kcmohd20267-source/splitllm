"""
Self-Verification module for SplitLLM v3.0.

Instead of: local model → wrong? → cloud
We do:       local model → verifier agent → confidence score
             → if uncertain: another local attempt
             → only then: Fireworks

This destroys token usage by catching failures locally before paying for cloud.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from splitllm.evaluator import ResponseEvaluator, EvalResult


@dataclass
class VerificationResult:
    """Result of the self-verification step."""
    passed: bool
    confidence: float            # 0-1
    attempts: int                # how many local attempts were made
    escalated: bool              # did we escalate to remote?
    reason: str


class VerifierAgent:
    """
    Verifies local model responses. If confidence is low, allows a retry
    before escalating to remote.

    Usage:
        verifier = VerifierAgent(max_retries=1)
        result = verifier.verify(query, response, evaluator, confidence=0.7)
        if result.escalated:
            # route to remote
    """

    def __init__(
        self,
        max_retries: int = 1,
        retry_confidence_threshold: float = 0.6,
        escalate_confidence_threshold: float = 0.4,
    ) -> None:
        self.max_retries = max_retries
        self.retry_threshold = retry_confidence_threshold
        self.escalate_threshold = escalate_confidence_threshold

    def verify(
        self,
        query: str,
        response: str,
        evaluator: ResponseEvaluator,
        confidence: float = 0.5,
        retry_fn: Optional[callable] = None,
    ) -> VerificationResult:
        """
        Verify a local response.

        Args:
            query: the original user query
            response: the local model's response
            evaluator: the 8-tier ResponseEvaluator
            confidence: the router brain's predicted confidence (0-1)
            retry_fn: optional callable that re-runs the local model for a retry

        Returns:
            VerificationResult with the decision
        """
        # Step 1: Run the 8-tier evaluator
        eval_result: EvalResult = evaluator.evaluate(query, response)

        # Step 2: Compute verification confidence
        # Blend: evaluator pass/fail + brain's predicted confidence
        if eval_result.passed:
            ver_conf = min(1.0, confidence + 0.2)
        else:
            ver_conf = confidence * 0.3  # failed eval → low confidence

        # Step 3: Decision tree
        attempts = 1

        # High confidence + eval passed → accept
        if ver_conf >= self.retry_threshold and eval_result.passed:
            return VerificationResult(
                passed=True, confidence=ver_conf, attempts=attempts,
                escalated=False, reason="evaluator passed + confidence ≥ threshold"
            )

        # Low confidence → escalate immediately (don't waste retries)
        if ver_conf < self.escalate_threshold:
            return VerificationResult(
                passed=False, confidence=ver_conf, attempts=attempts,
                escalated=True,
                reason=f"confidence {ver_conf:.0%} < escalate threshold {self.escalate_threshold:.0%}"
            )

        # Medium confidence → retry if allowed
        if retry_fn and attempts <= self.max_retries:
            retry_response = retry_fn()
            retry_eval = evaluator.evaluate(query, retry_response)
            attempts += 1

            if retry_eval.passed:
                retry_conf = min(1.0, confidence + 0.15)
                if retry_conf >= self.retry_threshold:
                    return VerificationResult(
                        passed=True, confidence=retry_conf, attempts=attempts,
                        escalated=False, reason="retry succeeded"
                    )

            # Retry also failed → escalate
            return VerificationResult(
                passed=False, confidence=ver_conf, attempts=attempts,
                escalated=True, reason=f"retry {attempts-1} failed, escalating"
            )

        # No retry available → escalate
        return VerificationResult(
            passed=False, confidence=ver_conf, attempts=attempts,
            escalated=True, reason="no retries left, escalating to remote"
        )
