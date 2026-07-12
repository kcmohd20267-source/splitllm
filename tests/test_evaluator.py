"""Tests for the ResponseEvaluator."""
import pytest
from splitllm.evaluator import ResponseEvaluator


@pytest.fixture
def evaluator():
    return ResponseEvaluator()


class TestSurfaceTier:
    def test_empty_output_fails(self, evaluator):
        r = evaluator.evaluate("any query", "")
        assert not r.passed
        assert r.checks["surface"] is False

    def test_short_output_fails(self, evaluator):
        r = evaluator.evaluate("any query", "hi")
        assert not r.passed

    def test_repetition_loop_fails(self, evaluator):
        r = evaluator.evaluate("hi", "hi hi hi hi hi hi hi hi hi hi hi hi hi hi hi")
        assert not r.passed
        assert r.checks["surface"] is False

    def test_unclosed_markdown_fails(self, evaluator):
        r = evaluator.evaluate("show code", "Here is code:\n```python\ndef x(): pass\n")
        assert not r.passed
        assert r.checks["surface"] is False

    def test_good_response_passes(self, evaluator):
        r = evaluator.evaluate("what is the capital of france",
                               "The capital of France is Paris.")
        assert r.passed


class TestSyntaxTier:
    def test_valid_python_passes(self, evaluator):
        resp = "Here:\n```python\ndef add(a, b):\n    return a + b\n```"
        r = evaluator.evaluate("write a function", resp)
        assert r.checks["python_syntax"] is True

    def test_invalid_python_fails(self, evaluator):
        resp = "Here:\n```python\ndef add(a, b\n    return a + b\n```"
        r = evaluator.evaluate("write a function", resp)
        assert r.checks["python_syntax"] is False


class TestJSONTier:
    def test_valid_json_passes(self, evaluator):
        resp = 'Result:\n```json\n{"status": "ok", "count": 3}\n```'
        r = evaluator.evaluate("return json", resp)
        assert r.checks["json_valid"] is True

    def test_invalid_json_fails(self, evaluator):
        resp = 'Result:\n```json\n{status: ok, count: 3}\n```'
        r = evaluator.evaluate("return json", resp)
        assert r.checks["json_valid"] is False


class TestAdvancedTiers:
    def test_deep_ast_fails(self):
        ev = ResponseEvaluator(max_ast_depth=5)
        deep = """
def f(x):
    def g(y):
        def h(z):
            def i(w):
                def j(v):
                    def k(u):
                        return u
                    return k(v)
                return j(w)
            return i(z)
        return h(y)
    return g(x)
"""
        r = ev.evaluate("write nested code", f"```python\n{deep}\n```")
        assert r.checks["ast_depth_safe"] is False

    def test_parrot_check_rejects_echo(self, evaluator):
        q = "What is the capital of France?"
        parrot = (q + " ") * 3
        r = evaluator.evaluate(q, parrot)
        assert r.checks["not_parroting"] is False

    def test_parrot_check_allows_genuine(self, evaluator):
        q = "What is the capital of France?"
        genuine = ("The capital of France is Paris, a major European city "
                   "on the Seine river. " * 2)
        r = evaluator.evaluate(q, genuine)
        assert r.checks["not_parroting"] is True

    def test_low_density_output_fails(self, evaluator):
        r = evaluator.evaluate("explain", "        " * 50)
        assert r.checks["token_density_healthy"] is False
