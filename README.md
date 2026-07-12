# 🧭 SplitLLM

> Production-inspired hybrid LLM router — local-first with cloud fallback.

SplitLLM routes each query to a **local model** (Ollama) or a **remote model**
(Fireworks AI) based on learned complexity, with multi-tier quality guardrails,
adaptive thresholding, adversarial input rejection, circuit breaker, dead-letter
queue, and budget caps. Simple queries never leave your machine — you only pay
for the hard ones.

## Why

Every time your chatbot answers "hi" or "thanks", you're paying GPT-4 prices for
it. Startups burn millions a year on API calls a laptop could've handled for
free. SplitLLM's router learns the difference and routes simple queries locally
for $0, escalating to the cloud only when the local model can't handle it — and
falling back automatically when the local response fails quality checks.

## Features

- **Logistic Regression complexity classifier** on 15 engineered features with
  a TF-IDF semantic blend — degrades gracefully to a heuristic when
  scikit-learn isn't installed.
- **Multi-tier response evaluator**: length, repetition, markdown integrity,
  Python AST syntax + depth, JSON validity, Levenshtein parrot check,
  token-density variance, and TF-IDF semantic alignment.
- **Adaptive threshold** — dynamically shifts based on rolling traffic.
- **Adversarial input guard** — blocks prompt-injection markers and malformed
  payloads before they reach any model.
- **Circuit breaker** — opens after 5 consecutive remote failures, blocking
  cascading outages.
- **Dead-letter queue** — captures requests that fail both pipelines for
  offline inspection.
- **Monthly budget cap** — hard ceiling on remote spend.
- **Trace IDs** on every request for cross-service telemetry.
- **Structured JSON logging** — ship straight to Datadog / Loki / CloudWatch.
- **REST API** (FastAPI) + **Streamlit dashboard** + **CLI**.

## Quick start

### Install

```bash
pip install splitllm[all]
```

Or from source:

```bash
git clone https://github.com/mohammedchallawala/splitllm.git
cd splitllm
pip install -e ".[dev]"
```

### Use as a library

```python
from splitllm import SplitLLM

router = SplitLLM(
    fireworks_api_key="fw-...",
    local_url="http://localhost:11434",
    local_model="phi3",
    monthly_budget_usd=50.0,
)

response, record = router.route_query("explain transformers")
print(f"[{record.trace_id}] routed via {record.path} in {record.latency_ms:.0f}ms")
```

### Use the CLI

```bash
# Route a single query
splitllm route "what is the capital of france" --verbose

# Start the REST API
splitllm serve --port 8000

# Launch the dashboard
splitllm dashboard

# Batch-evaluate a file of queries
splitllm batch queries.txt --json

# Show config + classifier mode
splitllm info
```

### Use the REST API

```bash
# Route a query
curl -X POST http://localhost:8000/route \
  -H "Content-Type: application/json" \
  -d '{"query": "explain transformers step by step"}'

# Health check
curl http://localhost:8000/health

# Prometheus metrics
curl http://localhost:8000/metrics
```

### Docker

```bash
# One command: Ollama + API + dashboard
docker compose up -d

# Pull the default local model
docker compose exec ollama ollama pull phi3
```

## Architecture

```
                    ┌──────────────────────────┐
   user query ───▶  │  AdversarialInputRejector │  ── rejected ──▶ 400
                    └──────────────┬───────────┘
                                   │ allowed
                                   ▼
                    ┌──────────────────────────┐
                    │  ComplexityClassifier     │
                    │  (LogReg + TF-IDF blend)  │
                    └──────────────┬───────────┘
                                   │
                      complexity < threshold?
                                   │
                    ┌──────────────┴───────────┐
                    ▼                          ▼
            ┌──────────────┐          ┌──────────────┐
            │  Local model │          │ Remote model │
            │  (Ollama)    │          │ (Fireworks)  │
            └──────┬───────┘          └──────┬───────┘
                   │                         │
                   ▼                         │
            ┌──────────────┐                 │
            │  Evaluator   │ ── fail ──────▶ │  (fallback)
            │  (8 tiers)   │                 │
            └──────┬───────┘                 │
                   │ pass                    │
                   ▼                         ▼
               response ◀────────────── response
                   │                         │
                   └──────────┬──────────────┘
                              ▼
                    metrics + trace_id logged
```

## Configuration

All settings load from environment variables or a `.env` file. See
[`.env.example`](.env.example) for the full list.

| Variable | Default | Description |
|----------|---------|-------------|
| `FIREWORKS_API_KEY` | `""` | Fireworks AI API key |
| `LOCAL_URL` | `http://localhost:11434` | Ollama base URL |
| `LOCAL_MODEL` | `phi3` | Local model name |
| `REMOTE_MODEL` | `accounts/fireworks/models/llama-v3-70b-instruct` | Remote model ID |
| `COMPLEXITY_THRESHOLD` | `0.55` | Base complexity threshold |
| `MONTHLY_BUDGET_USD` | `0.0` | Remote spend cap (0 = unlimited) |
| `ENABLE_ADAPTIVE_THRESHOLD` | `true` | Auto-shift threshold on traffic |
| `ENABLE_ADVERSARIAL_GUARD` | `true` | Reject prompt-injection inputs |
| `ENABLE_CIRCUIT_BREAKER` | `true` | Open after 5 remote failures |
| `ENABLE_DEAD_LETTER_QUEUE` | `true` | Capture double-failures |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

## API reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/route` | POST | Route a single query. Body: `{"query": "..."}` |
| `/health` | GET | Liveness + readiness probe |
| `/analytics` | GET | Full metrics dump (JSON) |
| `/metrics` | GET | Prometheus-format metrics |
| `/dead-letters` | GET | Peek at the dead-letter queue |
| `/reset` | POST | Reset all metrics (dev only) |

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Lint
ruff check src tests
black --check src tests

# Type check
mypy src/splitllm

# Pre-commit hooks
pre-commit install
pre-commit run --all-files
```

## Roadmap

SplitLLM v1.0 ships 16 of 100 planned industrial-grade upgrades. See
[`ROADMAP.md`](ROADMAP.md) for the full roadmap with status, effort, and impact
tags for every upgrade across all 5 layers (ML, evaluation, performance,
infrastructure, UI).

## License

MIT — see [`LICENSE`](LICENSE).

## Contributing

1. Pick a backlog item from [`ROADMAP.md`](ROADMAP.md).
2. Open an issue referencing the upgrade number.
3. Every module follows the same pattern: a standalone class in
   `router.py`, wired into `SplitLLM.__init__` + `route_query`, with metrics
   added to `_metrics` and a KPI card in `dashboard.py` if user-facing.
4. Add a test case in `tests/`.
5. Update `CHANGELOG.md` and the roadmap status.
