"""Tests for the v2.0 upgrades: ModelBrainDatabase + MultiModelCouncil."""
import pytest
from splitllm.memory import ModelBrainDatabase, ModelOutcome
from splitllm.council import MultiModelCouncil, CouncilDecision
from splitllm.evaluator import ResponseEvaluator


class TestModelBrainDatabase:
    def test_record_and_get_performance(self):
        db = ModelBrainDatabase()
        db.record(ModelOutcome(model_key="qwen2.5", category="code",
                               success=True, latency_ms=180, cost_usd=0.0, quality_score=0.92))
        db.record(ModelOutcome(model_key="qwen2.5", category="code",
                               success=True, latency_ms=200, cost_usd=0.0, quality_score=0.88))
        db.record(ModelOutcome(model_key="qwen2.5", category="code",
                               success=False, latency_ms=250, cost_usd=0.0, quality_score=0.3))

        perf = db.get_performance("qwen2.5", "code")
        assert perf is not None
        assert perf.total_tasks == 3
        assert perf.success_rate == pytest.approx(2/3, rel=0.01)
        assert perf.avg_latency_ms == pytest.approx(210, rel=0.01)

    def test_best_model_for(self):
        db = ModelBrainDatabase()
        # Qwen2.5: great at code
        for _ in range(10):
            db.record(ModelOutcome(model_key="qwen2.5", category="code",
                                   success=True, latency_ms=180, cost_usd=0.0, quality_score=0.9))
        # TinyLlama: bad at code
        for _ in range(8):
            db.record(ModelOutcome(model_key="tinyllama", category="code",
                                   success=False, latency_ms=80, cost_usd=0.0, quality_score=0.3))

        best = db.best_model_for("code", candidates=["qwen2.5", "tinyllama"])
        assert best == "qwen2.5"

    def test_insights(self):
        db = ModelBrainDatabase()
        for _ in range(10):
            db.record(ModelOutcome(model_key="qwen2.5", category="code",
                                   success=True, latency_ms=180, cost_usd=0.0, quality_score=0.9))
        for _ in range(8):
            db.record(ModelOutcome(model_key="tinyllama", category="code",
                                   success=False, latency_ms=80, cost_usd=0.0, quality_score=0.3))

        insights = db.get_insights()
        assert len(insights) > 0
        assert "qwen2.5" in insights[0]
        assert "outperformed" in insights[0]

    def test_stats(self):
        db = ModelBrainDatabase()
        db.record(ModelOutcome(model_key="phi3", category="chat",
                               success=True, latency_ms=120, cost_usd=0.0, quality_score=0.95))
        stats = db.stats()
        assert stats["total_outcomes"] == 1
        assert stats["models_tracked"] == 1

    def test_persistence(self, tmp_path):
        path = str(tmp_path / "memory.jsonl")
        db1 = ModelBrainDatabase(persist_path=path)
        db1.record(ModelOutcome(model_key="qwen2.5", category="code",
                                success=True, latency_ms=180, cost_usd=0.0, quality_score=0.92))

        db2 = ModelBrainDatabase(persist_path=path)
        perf = db2.get_performance("qwen2.5", "code")
        assert perf is not None
        assert perf.total_tasks == 1


class TestMultiModelCouncil:
    def test_single_model(self):
        ev = ResponseEvaluator()
        council = MultiModelCouncil(
            executor_fn=lambda q, m: ("Good response here that is long enough.", 100.0, 0.0, True),
            evaluator=ev,
        )
        decision = council.deliberate("test query", models=["qwen2.5"])
        assert decision.winner.model_key == "qwen2.5"
        assert decision.consensus is True

    def test_two_models_picks_better(self):
        ev = ResponseEvaluator()
        def executor(query, model_key):
            if model_key == "good_model":
                return ("Here is a detailed, correct response that addresses the query thoroughly.", 200.0, 0.0002, True)
            else:
                return ("bad", 100.0, 0.0, True)

        council = MultiModelCouncil(executor_fn=executor, evaluator=ev)
        decision = council.deliberate("explain transformers", models=["good_model", "bad_model"])
        assert decision.winner.model_key == "good_model"
        assert len(decision.all_votes) == 2
        assert decision.winner.final_score > decision.all_votes[1].final_score

    def test_scoring_weights(self):
        """Verify the 5-dimension scoring: Quality 35%, Speed 20%, Cost 20%, Reliability 15%, Security 10%"""
        assert MultiModelCouncil.WEIGHTS["quality"] == 0.35
        assert MultiModelCouncil.WEIGHTS["speed"] == 0.20
        assert MultiModelCouncil.WEIGHTS["cost"] == 0.20
        assert MultiModelCouncil.WEIGHTS["reliability"] == 0.15
        assert MultiModelCouncil.WEIGHTS["security"] == 0.10
        assert sum(MultiModelCouncil.WEIGHTS.values()) == 1.0

    def test_council_with_memory(self):
        ev = ResponseEvaluator()
        db = ModelBrainDatabase()
        # Record history: model_a is reliable, model_b is not
        for _ in range(5):
            db.record(ModelOutcome(model_key="model_a", category="code",
                                   success=True, latency_ms=200, cost_usd=0.0, quality_score=0.9))
        for _ in range(5):
            db.record(ModelOutcome(model_key="model_b", category="code",
                                   success=False, latency_ms=200, cost_usd=0.0, quality_score=0.3))

        def executor(query, model_key):
            return ("A reasonably good response that passes evaluation checks.", 200.0, 0.0, True)

        council = MultiModelCouncil(executor_fn=executor, evaluator=ev, memory=db)
        decision = council.deliberate("write code", models=["model_a", "model_b"], category="code")
        # model_a should win because it has higher reliability score
        assert decision.winner.model_key == "model_a"
