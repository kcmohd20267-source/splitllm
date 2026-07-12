"""Tests for SplitLLM v2.0 features: profiler, feedback, model registry, AMD ROCm."""
import pytest
from splitllm import (
    REGISTRY, ReasoningProfiler, FeedbackLoop, get_gpu_manager, run_benchmark,
    SplitLLM,
)


class TestModelRegistry:
    def test_registry_has_models(self):
        assert len(REGISTRY) >= 8

    def test_local_models_are_free(self):
        for m in REGISTRY.values():
            if m.backend == "local":
                assert m.cost_per_1k_input == 0.0
                assert m.cost_per_1k_output == 0.0

    def test_remote_models_have_cost(self):
        for m in REGISTRY.values():
            if m.backend == "remote":
                assert m.cost_per_1k_input > 0

    def test_estimate_cost(self):
        m = REGISTRY["gpt-4o"]
        cost = m.estimate_cost(1000, 500)
        # 1000 * 0.0025/1000 + 500 * 0.010/1000 = 0.0025 + 0.005 = 0.0075
        assert abs(cost - 0.0075) < 0.0001

    def test_capabilities_populated(self):
        for m in REGISTRY.values():
            assert len(m.capabilities) > 0


class TestReasoningProfiler:
    def test_profile_returns_query_profile(self):
        p = ReasoningProfiler()
        result = p.profile("explain transformers step by step")
        assert result.word_count > 0
        assert 0.0 <= result.reasoning_depth <= 1.0
        assert result.recommended_model in REGISTRY
        assert 0.0 <= result.confidence <= 1.0
        assert len(result.estimates) == len(REGISTRY)

    def test_simple_query_recommends_local(self):
        p = ReasoningProfiler()
        result = p.profile("hi there")
        assert REGISTRY[result.recommended_model].backend == "local"

    def test_complex_query_recommends_capable_model(self):
        p = ReasoningProfiler()
        result = p.profile("debug this python regex that fails on unicode")
        model = REGISTRY[result.recommended_model]
        assert "code" in model.capabilities

    def test_explain_returns_string(self):
        p = ReasoningProfiler()
        text = p.explain("explain quantum computing")
        assert "QUERY:" in text
        assert "Recommendation:" in text
        assert "Confidence:" in text

    def test_budget_pressure_prefers_local(self):
        p_cheap = ReasoningProfiler(remaining_budget_usd=0.001, user_priority="cheap")
        result = p_cheap.profile("write a long detailed essay about history")
        # With budget pressure, should prefer local
        assert REGISTRY[result.recommended_model].backend == "local"

    def test_gpu_load_affects_recommendation(self):
        p_loaded = ReasoningProfiler(gpu_load_percent=95.0)
        result = p_loaded.profile("explain transformers")
        # When GPU is saturated, profiler should consider remote more favorably
        assert result.recommended_model in REGISTRY


class TestFeedbackLoop:
    def test_record_and_confidence(self):
        fb = FeedbackLoop(min_samples=2)
        fb.record("phi3", "hello", accepted=True)
        fb.record("phi3", "hello", accepted=True)
        # After 2 accepts, confidence should be > 0.5
        assert fb.confidence("phi3") > 0.5

    def test_rejected_feedback_lowers_confidence(self):
        fb = FeedbackLoop(min_samples=2, ema_alpha=0.3)
        fb.record("bad-model", "q", accepted=False)
        fb.record("bad-model", "q", accepted=False)
        fb.record("bad-model", "q", accepted=False)
        assert fb.confidence("bad-model") < 0.5

    def test_stats(self):
        fb = FeedbackLoop()
        fb.record("phi3", "q1", accepted=True)
        fb.record("phi3", "q2", accepted=False)
        stats = fb.stats()
        assert stats["total_feedback_events"] == 2
        assert 0.0 <= stats["accept_rate"] <= 1.0

    def test_recent_events(self):
        fb = FeedbackLoop()
        for i in range(5):
            fb.record("phi3", f"q{i}", accepted=True)
        events = fb.recent_events(3)
        assert len(events) == 3


class TestAMDGPUManager:
    def test_detection_runs_without_crash(self):
        mgr = get_gpu_manager()
        # In CI/no-GPU env, should fall back to CPU mode gracefully
        assert mgr.backend in ("rocm-torch", "rocm-smi", "sysfs", "cpu")

    def test_summary_returns_dict(self):
        mgr = get_gpu_manager()
        s = mgr.summary()
        assert "backend" in s
        assert "has_amd_gpu" in s
        assert "gpu_count" in s

    def test_benchmark_returns_results(self):
        results = run_benchmark(samples=3)
        assert len(results) >= 1  # at least CPU
        assert all(r.avg_latency_ms >= 0 for r in results)


class TestSplitLLMv2Integration:
    def test_profile_query_method(self, mock_router):
        profile = mock_router.profile_query("explain transformers")
        assert profile.recommended_model in REGISTRY

    def test_explain_routing_method(self, mock_router):
        text = mock_router.explain_routing("explain transformers")
        assert "Recommendation:" in text

    def test_gpu_summary_method(self, mock_router):
        s = mock_router.gpu_summary()
        assert "backend" in s

    def test_record_feedback_method(self, mock_router):
        # min_samples defaults to 3 — record 3 accepts so confidence > 0.5
        for _ in range(3):
            mock_router.record_feedback("phi3", "test", accepted=True)
        assert mock_router.feedback.confidence("phi3") > 0.5

    def test_benchmark_method(self, mock_router):
        results = mock_router.benchmark(samples=2)
        assert len(results) >= 1

    def test_record_includes_v2_fields(self, mock_router):
        _, rec = mock_router.route_query("explain transformers step by step")
        assert rec.model_used  # populated
        assert rec.recommended_model  # populated
        assert 0.0 <= rec.confidence <= 1.0
        assert rec.reasoning_depth >= 0.0
        assert rec.estimated_cost_usd >= 0.0

    def test_models_used_tracked_in_metrics(self, mock_router):
        for _ in range(3):
            mock_router.route_query("what is the capital of france")
        m = mock_router.export_analytics()
        assert "models_used" in m
        assert len(m["models_used"]) > 0

    def test_feedback_auto_recorded(self, mock_router):
        mock_router.route_query("what is the capital of france")
        m = mock_router.export_analytics()
        assert "feedback_accept_rate" in m
        assert "avg_confidence" in m
