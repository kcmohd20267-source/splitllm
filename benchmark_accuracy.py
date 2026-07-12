#!/usr/bin/env python3
"""
SplitLLM Accuracy Benchmark

Run: python benchmark_accuracy.py

Tests 4 things:
1. Routing accuracy — did it pick the right model tier (local vs remote)?
2. Fallback accuracy — did the evaluator catch bad responses?
3. Cost savings — how much money was saved vs always-remote?
4. Latency improvement — how much faster vs always-remote?
"""
import sys
import os
import time
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from splitllm import SplitLLM
from splitllm.evaluator import ResponseEvaluator

# ─── Test dataset: 20 queries with KNOWN expected routing ───
TEST_CASES = [
    # (query, expected_path, category)
    # Simple queries → should route LOCAL
    ("hi there", "local", "chat"),
    ("what is 2 plus 2", "local", "chat"),
    ("what is the capital of france", "local", "chat"),
    ("tell me a joke", "local", "chat"),
    ("list three fruits", "local", "chat"),
    ("translate hello to french", "local", "chat"),
    ("spell mississippi", "local", "chat"),
    ("name a blue animal", "local", "chat"),
    ("what time is it", "local", "chat"),
    ("define photosynthesis", "local", "chat"),

    # Complex queries → should route REMOTE
    ("explain step by step how a transformer attention mechanism works", "remote", "code"),
    ("debug this python regex that fails on unicode characters", "remote", "code"),
    ("optimize this sql query joining four tables on composite keys", "remote", "code"),
    ("design a rate limiter using the token bucket algorithm", "remote", "code"),
    ("implement a red black tree deletion in c++", "remote", "code"),
    ("derive the gradient of softmax cross entropy", "remote", "math"),
    ("architect a multi tenant saas database schema", "remote", "code"),
    ("explain cap theorem with distributed database examples", "remote", "reasoning"),
    ("write unit tests for a distributed lock service", "remote", "code"),
    ("analyze the time complexity of memoized fibonacci", "remote", "code"),
]

def run_benchmark():
    print("=" * 70)
    print("🧭 SplitLLM Accuracy Benchmark")
    print("=" * 70)
    print()

    # Build router
    router = SplitLLM(fireworks_api_key="", local_model="phi3")
    evaluator = router.evaluator

    # Install simulated backend (swap with real Fireworks for real numbers)
    def sim_local(prompt):
        q = prompt.lower()
        if "hi" in q and len(q) < 12:
            return "hi hi hi hi hi hi hi hi hi hi hi hi hi hi hi hi hi", 120.0
        if len(prompt.split()) < 8:
            return f"Here is a brief answer about {prompt[:30]}. This is a short response.", 120.0
        return f"Here is a detailed answer about {prompt[:30]}. " * 3, 150.0

    def sim_remote(prompt):
        return (f"[70B MODEL] Comprehensive analysis of: {prompt[:60]}. "
                f"This response includes detailed reasoning, code examples, "
                f"and edge-case discussion as appropriate."), 850.0, True

    router._execute_local_request = sim_local
    router._execute_remote_request = sim_remote

    # Track results
    results = []
    correct_routing = 0
    correct_fallback = 0
    total_cost_splitllm = 0.0
    total_cost_always_remote = 0.0
    total_latency_splitllm = 0.0
    total_latency_always_remote = 0.0
    fallbacks = 0
    eval_passes = 0

    REMOTE_COST_PER_1K = 0.0007

    print(f"Testing {len(TEST_CASES)} queries...")
    print("-" * 70)
    print(f"{'#':>3} {'Expected':>8} {'Actual':>10} {'Route OK':>8} {'Eval':>6} {'Latency':>8} {'Cost':>10}")
    print("-" * 70)

    for i, (query, expected, category) in enumerate(TEST_CASES, 1):
        # Run through SplitLLM
        out, rec = router.route_query(query)

        # Check routing accuracy
        actual_path = rec.path
        if actual_path == "fallback":
            actual_tier = "remote"  # fallback ends up on remote
        else:
            actual_tier = actual_path

        route_correct = (actual_tier == expected)
        if route_correct:
            correct_routing += 1

        # Check eval
        if rec.eval_passed:
            eval_passes += 1
        if actual_path == "fallback":
            fallbacks += 1
            # Fallback is "correct" if the local response was actually bad
            ev = evaluator.evaluate(query, sim_local(query)[0])
            if not ev.passed:
                correct_fallback += 1

        # Cost calculation
        input_tokens = len(query) // 4
        output_tokens = len(out) // 4
        total_tokens = input_tokens + output_tokens

        if actual_path == "local":
            cost = 0.0
        else:
            cost = (total_tokens / 1000.0) * REMOTE_COST_PER_1K
        total_cost_splitllm += cost

        # Always-remote cost (what it would cost without SplitLLM)
        always_cost = (total_tokens / 1000.0) * REMOTE_COST_PER_1K
        total_cost_always_remote += always_cost

        # Latency
        total_latency_splitllm += rec.latency_ms
        total_latency_always_remote += 850.0  # simulated remote latency

        status = "✅" if route_correct else "❌"
        eval_status = "✅" if rec.eval_passed else "❌"

        print(f"{i:3} {expected:>8} {actual_path:>10} {status:>8} {eval_status:>6} "
              f"{rec.latency_ms:>7.0f}ms ${cost:.6f}")

        results.append({
            "query": query[:40], "expected": expected, "actual": actual_path,
            "correct": route_correct, "eval_passed": rec.eval_passed,
            "latency_ms": rec.latency_ms, "cost": cost,
        })

    # Calculate metrics
    n = len(TEST_CASES)
    routing_accuracy = correct_routing / n * 100
    eval_pass_rate = eval_passes / n * 100
    fallback_rate = fallbacks / n * 100
    cost_savings = ((total_cost_always_remote - total_cost_splitllm) / total_cost_always_remote * 100) if total_cost_always_remote > 0 else 0
    latency_improvement = ((total_latency_always_remote - total_latency_splitllm) / total_latency_always_remote * 100) if total_latency_always_remote > 0 else 0

    print()
    print("=" * 70)
    print("📊 RESULTS")
    print("=" * 70)
    print()
    print(f"  Routing Accuracy:     {routing_accuracy:.1f}%  ({correct_routing}/{n} correct)")
    print(f"  Eval Pass Rate:       {eval_pass_rate:.1f}%  ({eval_passes}/{n} passed)")
    print(f"  Fallback Rate:        {fallback_rate:.1f}%  ({fallbacks}/{n} escalated)")
    print(f"  Cost Savings:         {cost_savings:.1f}%  (${total_cost_splitllm:.6f} vs ${total_cost_always_remote:.6f})")
    print(f"  Latency Improvement:  {latency_improvement:.1f}%  ({total_latency_splitllm:.0f}ms vs {total_latency_always_remote:.0f}ms)")
    print()

    # Grade
    if routing_accuracy >= 90:
        grade = "A 🏆"
    elif routing_accuracy >= 80:
        grade = "B"
    elif routing_accuracy >= 70:
        grade = "C"
    else:
        grade = "D"
    print(f"  Overall Grade: {grade}")
    print()

    # Per-category breakdown
    print("📊 Per-Category:")
    for cat in ["chat", "code", "math", "reasoning"]:
        cat_results = [r for r in results if any(r["query"][:20] in q for q, _, c in TEST_CASES if c == cat)]
        if cat_results:
            cat_correct = sum(1 for r in cat_results if r["correct"])
            print(f"  {cat:12s}: {cat_correct}/{len(cat_results)} correct ({cat_correct/len(cat_results)*100:.0f}%)")

    print()
    print("=" * 70)
    print("To test with REAL Fireworks API:")
    print("  1. Set your API key: export FIREWORKS_API_KEY='fw_...'")
    print("  2. Comment out the sim_local/sim_remote lines above")
    print("  3. Run: python benchmark_accuracy.py")
    print("=" * 70)

    # Save results
    with open("benchmark_results.json", "w") as f:
        json.dump({
            "routing_accuracy": routing_accuracy,
            "eval_pass_rate": eval_pass_rate,
            "fallback_rate": fallback_rate,
            "cost_savings_pct": cost_savings,
            "latency_improvement_pct": latency_improvement,
            "total_cost_splitllm": total_cost_splitllm,
            "total_cost_always_remote": total_cost_always_remote,
            "results": results,
        }, f, indent=2)
    print(f"\n✅ Results saved to benchmark_results.json")


if __name__ == "__main__":
    run_benchmark()
