# Changelog

All notable changes to SplitLLM are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] — 2025-07-06

### Added — the "AI Operating System" upgrade

This release transforms SplitLLM from a binary local-vs-remote router into a
multi-model AI Operating System with a transparent reasoning profiler,
self-learning feedback, and AMD ROCm acceleration.

#### Multi-model registry (`models.py`)
- 11-model catalog: TinyLlama, Phi-3, Qwen2.5, Llama 3.1, Gemma 2,
  DeepSeek Coder (local); Llama 3 70B on Fireworks, GPT-4o, GPT-4o mini,
  Claude 3.5 Sonnet, Claude 3 Haiku (remote).
- Each model carries cost-per-1K-tokens, avg latency, max context, parameter
  count, and capability tags (chat / code / reasoning / math / creative / vision).

#### Reasoning Profiler (`profiler.py`)
- Pre-route analysis: estimates reasoning depth, code intensity, creative
  intensity, latency sensitivity, expected token counts, expected cost, and
  estimated latency for every candidate model.
- Recommends a model with a confidence score and a human-readable rationale.
- `splitllm profile "query"` CLI command shows the full decision breakdown.
- Dashboard "Reasoning Profiler" panel with candidate-model bar chart.

#### Multi-factor AI Router
- The router now considers 8 factors: prompt length, reasoning complexity,
  code vs writing, latency requirements, current GPU load, API costs,
  remaining budget, and user priority (fast / cheap / quality / balanced).
- The profiler's recommendation overrides the simple complexity-threshold
  decision when available.

#### Self-learning feedback loop (`feedback.py`)
- EMA-based per-model confidence tracker. Every route records accept/reject
  (eval pass = accept, eval fail = reject). Confidence drifts toward 1.0 or
  0.0 based on outcomes.
- Manual feedback API: `router.record_feedback(model, query, accepted)`.
- Dashboard shows live accept rate + average confidence.

#### AMD ROCm acceleration (`amd_rocm.py`)
- Auto-detects AMD GPUs via PyTorch ROCm, `rocm-smi`, or `/sys/class/kfd/`.
- Live GPU utilization + VRAM + temperature + power monitoring.
- `splitllm benchmark` CLI command runs CPU-vs-AMD-GPU comparison and prints
  the comparison table judges remember.
- Dashboard "CPU vs AMD GPU benchmark" panel with one-click run.
- Falls back gracefully to CPU-only mode when no AMD GPU is present.

#### Ops-center dashboard
- New KPI layout matching the production-ops-center spec:
  Requests / Money Saved / GPU Usage / Latency / Budget Remaining / Confidence.
- Local-vs-cloud distribution bars (green ████ vs red ████).
- Model usage breakdown chart.
- Reasoning Profiler panel with candidate-model scoring.
- Benchmark comparison table.

#### CLI additions
- `splitllm profile "query"` — Reasoning Profiler
- `splitllm benchmark` — CPU vs AMD GPU benchmark
- `splitllm models` — list the model registry
- `splitllm fault-test remote-down|gpu-oom|budget-hit|api-limit` — fault injection

#### Fault tolerance
- `splitllm fault-test` command simulates 4 fault scenarios and shows the
  router surviving each: remote endpoint down (circuit breaker), GPU OOM
  (profiler escalates to remote), budget cap hit (blocks remote), API limit
  exceeded (circuit open).

### Tests
- 77 tests pass (up from 51 in v1.0), covering the new profiler, feedback
  loop, model registry, AMD GPU manager, and v2.0 router integration.

---

## [1.0.0] — 2025-07-06

### Added — initial production release
- `SplitLLM` class orchestrating local (Ollama) + remote (Fireworks) routing.
- `ComplexityClassifier` — Logistic Regression on 15 features with TF-IDF
  semantic blend; heuristic fallback without sklearn.
- `ResponseEvaluator` — 8-tier quality guardrail (surface/syntax/JSON/AST
  depth/parrot/density/alignment).
- `AdaptiveThreshold`, `AdversarialInputRejector`, `CircuitBreaker`,
  `DeadLetterQueue`, budget caps, trace IDs, backoff+jitter, session pooling.
- `pyproject.toml` with optional extras, `src/splitllm/` package layout.
- `splitllm` CLI: `route`, `serve`, `dashboard`, `info`, `batch`, `version`.
- FastAPI server with `/route`, `/health`, `/analytics`, `/metrics`,
  `/dead-letters`, `/reset`.
- `pydantic-settings` config, structured JSON logging, pytest suite (51 tests).
- Dockerfile + docker-compose, GitHub Actions CI, pre-commit hooks.
- 51 tests passing.
