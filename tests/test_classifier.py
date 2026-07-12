"""Tests for the ComplexityClassifier."""
import pytest
from splitllm.classifier import ComplexityClassifier


class TestComplexityClassifier:
    def test_simple_query_scores_low(self):
        clf = ComplexityClassifier()
        score = clf.analyze_complexity("hi there")
        assert score < 0.1, f"expected low score, got {score}"

    def test_complex_query_scores_high(self):
        clf = ComplexityClassifier()
        score = clf.analyze_complexity(
            "explain step by step how a transformer attention mechanism works"
        )
        assert score > 0.9, f"expected high score, got {score}"

    def test_coding_query_scores_high(self):
        clf = ComplexityClassifier()
        score = clf.analyze_complexity(
            "debug this python regex that fails on unicode characters"
        )
        assert score > 0.9

    def test_factual_query_scores_moderate(self):
        clf = ComplexityClassifier()
        score = clf.analyze_complexity("what is the capital of france")
        assert 0.1 < score < 0.5

    def test_score_bounded_in_unit_interval(self):
        clf = ComplexityClassifier()
        for q in ["", "a", "x" * 1000, "explain " * 50]:
            score = clf.analyze_complexity(q)
            assert 0.0 <= score <= 1.0

    def test_explain_returns_dict_with_score(self):
        clf = ComplexityClassifier()
        info = clf.explain("debug this python regex")
        assert "score" in info
        assert "mode" in info
        assert info["mode"] in ("ml", "heuristic")
        assert "top_features" in info
        assert isinstance(info["top_features"], list)

    def test_semantic_blend_can_be_disabled(self):
        clf = ComplexityClassifier(semantic_blend=0.0)
        # Should not raise, should still return a valid score
        score = clf.analyze_complexity("explain transformers")
        assert 0.0 <= score <= 1.0
