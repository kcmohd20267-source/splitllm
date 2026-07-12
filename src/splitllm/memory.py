"""
Model Brain Database — persistent memory of model performance.

Tracks per-model per-category results, cost history, and success rates.
The Router Brain queries this before making decisions, so routing is informed
by real historical performance, not just heuristics.

The reviewer's vision:
  Router → Memory → Previous Results → Cost History → Model Performance → Decision

Example: "The last 200 coding tasks: Claude was better by 14%"
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ModelOutcome:
    """One historical outcome for a (model, category) pair."""
    model_key: str
    category: str
    success: bool
    latency_ms: float
    cost_usd: float
    quality_score: float  # 0-1 from evaluator
    timestamp: float = field(default_factory=time.time)
    query_preview: str = ""


@dataclass
class ModelPerformanceSummary:
    """Aggregated performance for a model on a category."""
    model_key: str
    category: str
    total_tasks: int
    success_rate: float
    avg_latency_ms: float
    avg_cost_usd: float
    avg_quality: float
    last_10_success_rate: float  # recent trend
    better_than_baseline_by: float = 0.0  # vs the average model


class ModelBrainDatabase:
    """
    Persistent memory of model performance.

    Stores every routing outcome and provides aggregated stats that the Router
    Brain uses for model simulation. This is the "learning memory" the reviewer
    asked for — the system remembers what worked.

    Usage:
        db = ModelBrainDatabase()
        db.record(ModelOutcome(model_key="qwen2.5", category="code",
                               success=True, latency_ms=180, cost_usd=0.0,
                               quality_score=0.92))
        summary = db.get_performance("qwen2.5", "code")
        # → success_rate=92%, avg_latency=180ms, avg_quality=0.92

        best = db.best_model_for("code")
        # → "qwen2.5" (learned from history)
    """

    def __init__(self, max_history: int = 10000, persist_path: Optional[str] = None) -> None:
        self._lock = threading.Lock()
        self._history: deque = deque(maxlen=max_history)
        self._by_model_category: Dict[str, Dict[str, List[ModelOutcome]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self._persist_path = Path(persist_path) if persist_path else None
        if self._persist_path and self._persist_path.exists():
            self._load()

    def record(self, outcome: ModelOutcome) -> None:
        """Record a model outcome. Thread-safe."""
        with self._lock:
            self._history.append(outcome)
            self._by_model_category[outcome.model_key][outcome.category].append(outcome)
            # Keep per-model-category lists bounded
            cat_list = self._by_model_category[outcome.model_key][outcome.category]
            if len(cat_list) > 500:
                self._by_model_category[outcome.model_key][outcome.category] = cat_list[-500:]
        if self._persist_path:
            self._save()

    def get_performance(self, model_key: str, category: str) -> Optional[ModelPerformanceSummary]:
        """Get aggregated performance for a model on a category."""
        with self._lock:
            outcomes = self._by_model_category.get(model_key, {}).get(category, [])
            if not outcomes:
                return None

            total = len(outcomes)
            successes = sum(1 for o in outcomes if o.success)
            recent = outcomes[-10:]
            recent_successes = sum(1 for o in recent if o.success)

            avg_lat = sum(o.latency_ms for o in outcomes) / total
            avg_cost = sum(o.cost_usd for o in outcomes) / total
            avg_quality = sum(o.quality_score for o in outcomes) / total
            recent_rate = recent_successes / len(recent) if recent else 0.0

            return ModelPerformanceSummary(
                model_key=model_key, category=category,
                total_tasks=total,
                success_rate=successes / total,
                avg_latency_ms=avg_lat,
                avg_cost_usd=avg_cost,
                avg_quality=avg_quality,
                last_10_success_rate=recent_rate,
            )

    def best_model_for(self, category: str, candidates: Optional[List[str]] = None) -> Optional[str]:
        """
        Pick the best model for a category based on historical performance.
        Uses a weighted score: 50% success_rate + 30% quality + 20% recent_trend.
        """
        with self._lock:
            if candidates is None:
                candidates = list(self._by_model_category.keys())

            best_score = -1.0
            best_model: Optional[str] = None

            for model_key in candidates:
                outcomes = self._by_model_category.get(model_key, {}).get(category, [])
                if not outcomes:
                    continue
                total = len(outcomes)
                success_rate = sum(1 for o in outcomes if o.success) / total
                avg_quality = sum(o.quality_score for o in outcomes) / total
                recent = outcomes[-10:]
                recent_rate = sum(1 for o in recent if o.success) / len(recent) if recent else 0.0

                score = 0.5 * success_rate + 0.3 * avg_quality + 0.2 * recent_rate
                if score > best_score:
                    best_score = score
                    best_model = model_key

            return best_model

    def get_insights(self) -> List[str]:
        """Human-readable insights like 'Claude was better by 14% on coding tasks'."""
        with self._lock:
            insights: List[str] = []
            categories_seen: set = set()

            for model_key, cats in self._by_model_category.items():
                for category, outcomes in cats.items():
                    if category in categories_seen or len(outcomes) < 5:
                        continue
                    categories_seen.add(category)

                    # Compare models on this category
                    model_rates: Dict[str, float] = {}
                    for mk in self._by_model_category:
                        cat_outcomes = self._by_model_category[mk].get(category, [])
                        if len(cat_outcomes) >= 3:
                            rate = sum(1 for o in cat_outcomes if o.success) / len(cat_outcomes)
                            model_rates[mk] = rate

                    if len(model_rates) >= 2:
                        best_model = max(model_rates, key=model_rates.get)
                        worst_model = min(model_rates, key=model_rates.get)
                        diff = (model_rates[best_model] - model_rates[worst_model]) * 100
                        if diff > 5:
                            insights.append(
                                f"{best_model} outperformed {worst_model} by {diff:.0f}% on {category} tasks "
                                f"({len(outcomes)} samples)"
                            )
            return insights

    def stats(self) -> Dict[str, Any]:
        """Summary stats for the dashboard."""
        with self._lock:
            total = len(self._history)
            if total == 0:
                return {"total_outcomes": 0, "models_tracked": 0, "categories_tracked": 0}

            categories: set = set()
            for cats in self._by_model_category.values():
                categories.update(cats.keys())

            return {
                "total_outcomes": total,
                "models_tracked": len(self._by_model_category),
                "categories_tracked": len(categories),
                "insights": self.get_insights(),
            }

    def _save(self) -> None:
        """Persist to disk as JSONL."""
        if not self._persist_path:
            return
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._persist_path, "w") as f:
                for outcome in self._history:
                    f.write(json.dumps(asdict(outcome)) + "\n")
        except Exception:
            pass  # persistence is best-effort

    def _load(self) -> None:
        """Load from disk."""
        if not self._persist_path or not self._persist_path.exists():
            return
        try:
            with open(self._persist_path, "r") as f:
                for line in f:
                    data = json.loads(line.strip())
                    outcome = ModelOutcome(**data)
                    self._history.append(outcome)
                    self._by_model_category[outcome.model_key][outcome.category].append(outcome)
        except Exception:
            pass  # loading is best-effort
