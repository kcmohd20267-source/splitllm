"""
Adaptive Learning for SplitLLM v3.0.

Multi-armed bandit using Thompson Sampling. Each model is an "arm"; each
routing decision is a "pull"; success/failure is the reward signal. The bandit
learns which models work best for which query categories over time.

This replaces static routing rules (math→local, code→Kimi) with learned
per-category success rates that update on every request.

Usage:
    bandit = AdaptiveBandit()
    bandit.record("qwen2.5", "code", success=True)
    bandit.record("qwen2.5", "code", success=False)
    confidence = bandit.confidence("qwen2.5", "code")  # 0-1
    best = bandit.best_model_for("code")  # the model with highest sampled success
"""
from __future__ import annotations

import math
import random
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ModelStats:
    """Per-model per-category success statistics (Beta distribution params)."""
    # Beta(α, β) — α = successes + 1, β = failures + 1
    alpha: float = 1.0
    beta: float = 1.0
    total_pulls: int = 0

    @property
    def mean(self) -> float:
        """Expected success probability."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        """Variance of the Beta distribution."""
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    def sample(self) -> float:
        """Thompson Sampling: draw from the Beta posterior."""
        return random.betavariate(self.alpha, self.beta)

    def record(self, success: bool) -> None:
        self.total_pulls += 1
        if success:
            self.alpha += 1.0
        else:
            self.beta += 1.0


class AdaptiveBandit:
    """
    Multi-armed bandit using Thompson Sampling.

    Tracks per-model per-category success rates. The Router Brain queries
    `confidence(model, category)` to get the expected success probability,
    and `best_model_for(category)` to get the Thompson-sampled best choice.
    """

    def __init__(
        self,
        categories: Optional[List[str]] = None,
        models: Optional[List[str]] = None,
        min_samples: int = 3,        # before this, return neutral 0.5
        decay: float = 0.995,        # exponential decay for old data (0-1)
    ) -> None:
        self.min_samples = int(min_samples)
        self.decay = float(decay)
        self._lock = threading.Lock()
        # _stats[model_key][category] = ModelStats
        self._stats: Dict[str, Dict[str, ModelStats]] = defaultdict(
            lambda: defaultdict(ModelStats)
        )
        # Global per-model stats (across all categories)
        self._global_stats: Dict[str, ModelStats] = defaultdict(ModelStats)

        # Pre-initialize if categories/models provided
        if categories and models:
            for m in models:
                for c in categories:
                    self._stats[m][c]  # touch to create
                self._global_stats[m]  # touch to create

    def record(self, model_key: str, category: str, success: bool) -> None:
        """Record a routing outcome."""
        with self._lock:
            # Apply decay to old data (makes the bandit adapt to drift)
            self._decay_model(model_key, category)
            self._stats[model_key][category].record(success)
            self._global_stats[model_key].record(success)

    def _decay_model(self, model_key: str, category: str) -> None:
        """Apply exponential decay to one model's stats (call before recording)."""
        if self.decay >= 1.0:
            return
        s = self._stats[model_key][category]
        s.alpha = 1.0 + (s.alpha - 1.0) * self.decay
        s.beta = 1.0 + (s.beta - 1.0) * self.decay
        g = self._global_stats[model_key]
        g.alpha = 1.0 + (g.alpha - 1.0) * self.decay
        g.beta = 1.0 + (g.beta - 1.0) * self.decay

    def confidence(self, model_key: str, category: Optional[str] = None) -> float:
        """
        Expected success probability for a model on a category.
        Returns 0.5 if too few samples.
        """
        with self._lock:
            if category:
                s = self._stats[model_key][category]
                if s.total_pulls < self.min_samples:
                    # Fall back to global stats
                    g = self._global_stats[model_key]
                    if g.total_pulls < self.min_samples:
                        return 0.5
                    return g.mean
                return s.mean
            else:
                g = self._global_stats[model_key]
                if g.total_pulls < self.min_samples:
                    return 0.5
                return g.mean

    def sample(self, model_key: str, category: Optional[str] = None) -> float:
        """
        Thompson Sampling: draw from the Beta posterior.
        Use this for exploration (the Router Brain uses it for model simulation).
        """
        with self._lock:
            if category:
                s = self._stats[model_key][category]
                if s.total_pulls < self.min_samples:
                    return 0.5  # neutral when unexplored
                return s.sample()
            else:
                g = self._global_stats[model_key]
                if g.total_pulls < self.min_samples:
                    return 0.5
                return g.sample()

    def best_model_for(
        self, category: str, candidates: List[str],
    ) -> Optional[str]:
        """
        Thompson Sampling: pick the best model for a category.
        Draws one sample per candidate and returns the highest.
        """
        if not candidates:
            return None
        samples = [(m, self.sample(m, category)) for m in candidates]
        samples.sort(key=lambda x: -x[1])
        return samples[0][0]

    def stats(self) -> Dict[str, Dict[str, float]]:
        """Return a summary of all learned stats."""
        with self._lock:
            result: Dict[str, Dict[str, float]] = {}
            for model, cats in self._stats.items():
                result[model] = {}
                for cat, s in cats.items():
                    if s.total_pulls > 0:
                        result[model][cat] = round(s.mean, 3)
                g = self._global_stats[model]
                if g.total_pulls > 0:
                    result[model]["_global"] = round(g.mean, 3)
            return result

    def recent_learnings(self, n: int = 10) -> List[Dict]:
        """Return the most recently updated model/category pairs."""
        with self._lock:
            all_stats = []
            for model, cats in self._stats.items():
                for cat, s in cats.items():
                    if s.total_pulls > 0:
                        all_stats.append({
                            "model": model,
                            "category": cat,
                            "success_rate": round(s.mean, 3),
                            "pulls": s.total_pulls,
                        })
            all_stats.sort(key=lambda x: -x["pulls"])
            return all_stats[:n]
