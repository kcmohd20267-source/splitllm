# SplitLLM — Roadmap

> **SplitLLM v1.0** ships with 16 of the 100 proposed industrial-grade
> upgrades already baked in. This document tracks the full roadmap so teams
> can claim backlog items and extend the platform.

Each upgrade is tagged with:

- **Status**: ✅ shipped in v1.0 · 🚧 next-priority · 📋 backlog · 🔬 research
- **Effort**: S (<1 day) · M (1–3 days) · L (1+ week)
- **Impact**: 🔥 high · ⚡ medium · 💤 low
- **Layer**: where in the stack it lives

---

## Layer 1 — Machine Learning & Routing Core (1–20)

| # | Upgrade | Status | Effort | Impact | Notes |
|---|---------|--------|--------|--------|-------|
| 1 | Adaptive Boundary Calibration | ✅ v1.0 | S | 🔥 | `AdaptiveThreshold` — rolling 50-query mean shifts threshold in [0.35, 0.75] |
| 2 | RL Feedback Loop | 🚧 next | L | 🔥 | Wire evaluator failures → buffer dataset → nightly LR retrain |
| 3 | Multi-Model Local Tiers | 🚧 next | M | 🔥 | 1.5B / 8B / remote — needs `local_model_tiers: dict[float, str]` |
| 4 | Online Passive-Aggressive Classifier | 📋 | M | ⚡ | Swap LR for `PassiveAggressiveClassifier` — per-request weight updates |
| 5 | Context-Window Length Penalizer | 📋 | S | ⚡ | Add `context_tokens` to feature vector; penalty if > local VRAM |
| 6 | Cross-Entropy Calibration | 📋 | S | 💤 | Temperature scaling on LR `predict_proba` |
| 7 | Local Embedding Similarity | 🔬 | L | 🔥 | Mini sentence-transformer (384-dim) vs known-complex corpus |
| 8 | Async Pre-Routing Predictions | 📋 | M | ⚡ | Score next message while current streams |
| 9 | Tokenizer Alignment Check | 📋 | S | 💤 | Use `tiktoken` for exact token counts vs `len/4` heuristic |
| 10 | Custom Quantization Scale Adjuster | 📋 | S | 💤 | Read Ollama model card; raise threshold if quant ≤ 4-bit |
| 11 | System Prompt Weighting | 📋 | S | ⚡ | Extract system prompts as a feature |
| 12 | Sliding Context Window Feature | 📋 | S | ⚡ | Track session length history as feature #16 |
| 13 | Batch Prompt Vectorization | 📋 | M | ⚡ | NumPy matrix ops for batched scoring |
| 14 | Time-of-Day Traffic Weighting | 📋 | S | 💤 | Lower threshold during peak hours |
| 15 | Adversarial Input Rejector | ✅ v1.0 | S | 🔥 | `AdversarialInputRejector` — injection markers + ctrl-char flood + length cap |
| 16 | User-Intent Clustering | 📋 | M | ⚡ | Mini K-Means on TF-IDF → bucket before weighting |
| 17 | Dynamic Feature Selection | 📋 | M | 💤 | Runtime ablation; prune zero-variance features |
| 18 | Sparse Matrix Acceleration | 📋 | M | 💤 | SciPy sparse for sub-ms classification |
| 19 | Prompt Entropy Analyzer | 📋 | S | ⚡ | Char/word randomness → detect automated loops |
| 20 | Local Execution Cost Weight | 📋 | M | ⚡ | Read thermal/throttle state → adjust threshold |

**Layer 1**: 2 shipped, 6 next-priority, 10 backlog, 2 research.

---

## Layer 2 — Multi-Tier Local Evaluation & Guardrails (21–40)

| # | Upgrade | Status | Effort | Impact | Notes |
|---|---------|--------|--------|--------|-------|
| 21 | AST Depth Check | ✅ v1.0 | S | 🔥 | `_ast_depth()` — max nesting 25, blocks stack-overflow code |
| 22 | JSON Schema Strict Validator | 🚧 next | M | 🔥 | Current: `json.loads`. Upgrade: `jsonschema` with pre-compiled schemas |
| 23 | Repetition Frequency Spectrogram | 📋 | M | ⚡ | N-gram freq analysis beyond current unique-ratio check |
| 24 | Hallucination Redaction Layer | 📋 | S | ⚡ | Regex strip `User:`/`Assistant:` bleed |
| 25 | Refusal Sentence Matcher | 📋 | S | ⚡ | Detect empty boilerplate refusals → clean fallback |
| 26 | Streaming Partial Evaluator | 🔬 | L | 🔥 | Evaluate first 32 tokens; cancel + fallback if corrupted |
| 27 | Semantic Drift Anchor | 📋 | M | ⚡ | Cosine sim on intermediate chunks of long responses |
| 28 | Regex Bracket Balancer | 📋 | S | ⚡ | Pre-render bracket count check |
| 29 | Language Identification | 📋 | S | ⚡ | `langdetect` — flag unexpected language switches |
| 30 | Unclosed Markdown Repair | 📋 | S | 💤 | Auto-inject closing ``` fences |
| 31 | Banned Token Filter | 📋 | S | 💤 | Catch system/internal token leaks |
| 32 | Levenshtein Deduplicator | ✅ v1.0 | S | 🔥 | `_parrot_check()` — rejects responses echoing the prompt (ratio ≥ 0.9) |
| 33 | Token Density Variance | ✅ v1.0 | S | ⚡ | `_token_density_ok()` — flags low-entropy outputs (all whitespace etc.) |
| 34 | Code Execution Dry-Run | 🔬 | L | 🔥 | Sandboxed subprocess compile check |
| 35 | Preserved Whitespace Linting | 📋 | S | 💤 | Validate indentation |
| 36 | Semantic Entity Counter | 📋 | M | ⚡ | Track if prompt nouns vanish from response |
| 37 | Stop-Token Enforcement | 📋 | S | ⚡ | Intercept missing stop-token signals |
| 38 | Sentiment Flipping Interceptor | 📋 | M | 💤 | Detect mid-generation toxicity flips |
| 39 | Strict Type-Casting Verification | 📋 | M | 💤 | For structured-output routing |
| 40 | Whitespace Truncation Optimizer | 📋 | S | 💤 | Trim leading/trailing padding |

**Layer 2**: 3 shipped, 1 next-priority, 13 backlog, 3 research.

---

## Layer 3 — Performance, Concurrency & Resiliency (41–60)

| # | Upgrade | Status | Effort | Impact | Notes |
|---|---------|--------|--------|--------|-------|
| 41 | Exponential Backoff w/ Full Jitter | ✅ v1.0 | S | 🔥 | `random.uniform(0, base * 2^attempt)` in `_execute_remote_request` |
| 42 | Circuit Breaker | ✅ v1.0 | M | 🔥 | `CircuitBreaker` — 5 failures → 60s open → half-open probe |
| 43 | Non-Blocking Thread Pool | 📋 | M | ⚡ | `ThreadPoolExecutor` for classification |
| 44 | Streaming Response Generator | 🔬 | L | 🔥 | Wrap `route_query` as async generator yielding tokens |
| 45 | Thread-Safe Atomic Metric Tickers | ✅ v1.0 | S | ⚡ | `threading.Lock` around all metric mutations |
| 46 | Local Endpoint Health Check | 📋 | S | ⚡ | 5s polling → fallback-only mode if local down |
| 47 | HTTP Connection Pooling | ✅ v1.0 | S | 🔥 | `requests.Session` with `HTTPAdapter(pool_connections=10, pool_maxsize=20)` |
| 48 | Dynamic Client-Side Timeouts | 📋 | S | ⚡ | Adjust `remote_timeout` based on rolling latency |
| 49 | Async Evaluation Pipelines | 📋 | M | ⚡ | Run evaluator on concurrent worker |
| 50 | Hardware-Accelerated TF-IDF | 📋 | L | 💤 | C-extension or SIMD for vector ops |
| 51 | Zero-Copy Memory Allocations | 📋 | M | 💤 | Minimize intermediate arrays |
| 52 | Graceful Multi-Client Teardown | 📋 | S | ⚡ | `atexit` handler flushes logs |
| 53 | Dead-Letter Queue | ✅ v1.0 | S | 🔥 | `DeadLetterQueue` — captures double-failures for offline inspection |
| 54 | In-Memory Volatile Queue Buffers | 📋 | S | ⚡ | Buffer logs before bulk disk write |
| 55 | Priority Pre-emption Queuing | 📋 | M | ⚡ | Admin tasks skip traffic backlog |
| 56 | Remote Model Array Fallbacks | 🚧 next | S | 🔥 | Backup remote models if primary 500s |
| 57 | Distributed Metrics Broadcasting | 📋 | L | ⚡ | Prometheus / OpenTelemetry export |
| 58 | Pre-Fetched Streaming Headers | 📋 | M | 💤 | TLS handshake during local eval |
| 59 | Thread Isolation Enforcements | 📋 | M | ⚡ | Per-session sandboxes |
| 60 | Warm-Boot Context Preloading | 📋 | M | 💤 | Pin base weights in CPU cache |

**Layer 3**: 5 shipped, 1 next-priority, 12 backlog, 2 research.

---

## Layer 4 — Infrastructure, Architecture & FinTech (61–80)

| # | Upgrade | Status | Effort | Impact | Notes |
|---|---------|--------|--------|--------|-------|
| 61 | Live API Pricing Feed | 🚧 next | M | 🔥 | Pull current token costs from Fireworks/OpenAI; update `REMOTE_COST_PER_1K` |
| 62 | Semantic Memory Cache | 🚧 next | M | 🔥 | Vector-similarity cache for exact-repeat answers (<5ms, $0) |
| 63 | Multi-Region Cloud Target Selection | 📋 | L | ⚡ | Geo-routing to closest region |
| 64 | Quantized Native Embedding Footprints | 📋 | M | 💤 | Store embeddings at 8-bit |
| 65 | Hardware Resource Monitor | 🚧 next | M | 🔥 | `psutil` — adjust routing if VRAM/RAM tight |
| 66 | Encrypted Token Management | 📋 | S | ⚡ | HashiCorp Vault / AWS Secrets Manager integration |
| 67 | Compressed Local DB Archiving | 📋 | M | 💤 | Parquet/SQLite for query history |
| 68 | Stateless Request Routing | ✅ v1.0 | S | ⚡ | Router holds no per-request state; metrics are aggregate-only |
| 69 | Docker Multi-Stage Deployments | 📋 | S | ⚡ | `Dockerfile` + `docker-compose.yml` |
| 70 | Local Server CPU Core Pinning | 📋 | S | 💤 | `taskset` for eval subprocesses |
| 71 | Dynamic Target Context Window Sizing | 📋 | M | 💤 | Adjust based on GPU temp |
| 72 | Network Bandwidth Compression | 📋 | M | 💤 | gzip payloads |
| 73 | Token Cost Budgeting Caps | ✅ v1.0 | S | 🔥 | `monthly_budget_usd` param; blocks remote when hit |
| 74 | Automated Offline Backup | 📋 | S | ⚡ | Cron dump of analytics to S3 |
| 75 | Hardware Agnostic Inference Switches | 📋 | M | 💤 | AMD/Intel/Nvidia auto-detect |
| 76 | Telemetry Trace ID Injections | ✅ v1.0 | S | 🔥 | `_gen_trace_id()` — 12-char hex per request, in `QueryRecord.trace_id` |
| 77 | Microsecond Latency Profilers | 📋 | S | ⚡ | `time.perf_counter_ns()` instrumentation |
| 78 | Dynamic Input Padding Optimizers | 📋 | S | 💤 | Strip bloated whitespace pre-routing |
| 79 | Local Port Multiplexing | 📋 | M | 💤 | Multi-instance load balancing |
| 80 | Cold Start Pre-Warming | 📋 | S | ⚡ | Synthetic queries on startup |

**Layer 4**: 4 shipped, 4 next-priority, 12 backlog.

---

## Layer 5 — UI, Dashboard & Observability (81–100)

| # | Upgrade | Status | Effort | Impact | Notes |
|---|---------|--------|--------|--------|-------|
| 81 | Real-Time WebSocket Streaming | 🔬 | L | 🔥 | Streamlit native rerun is OK for now; upgrade to `streamlit-webrtc` for true push |
| 82 | Interactive Feature Explainer | ✅ v1.0 | S | ⚡ | Complexity inspector shows top feature contributions |
| 83 | Color-Blind Friendly Layouts | 📋 | S | ⚡ | Add patterns (stripes/dots) to color-coded bars |
| 84 | Historical Log Search Filter | ✅ v1.0 | S | 🔥 | Keyword + path + eval + complexity + latency filters in expander |
| 85 | One-Click Live Traffic Toggles | ✅ v1.0 | S | 🔥 | ▶ Start / ⏹ Stop buttons + speed slider |
| 86 | Exportable PDF Financial Summary | 🚧 next | M | 🔥 | `reportlab` one-click PDF of cost-saved metrics |
| 87 | Interactive Code-Diff Viewer | 📋 | M | ⚡ | Side-by-side local-fail vs remote-success |
| 88 | System Mode Status Badges | ✅ v1.0 | S | ⚡ | Green "ML" / amber "HEURISTIC" pill at top |
| 89 | Rolling 24-Hour Cost Gauges | 📋 | M | ⚡ | Speedometer chart for daily savings |
| 90 | Granular Model Mix Wheels | 📋 | S | 💤 | Pie chart per local model tier |
| 91 | Embedded Model Performance Scoreboards | 📋 | M | ⚡ | Accuracy metrics per local model |
| 92 | Drill-Down Metric Viewers | 📋 | M | ⚡ | Click chart → detail view |
| 93 | System Latency Histograms | ✅ v1.0 | S | 🔥 | Binned latency distribution with p50/p95 |
| 94 | Custom Complexity Threshold Sliders | ✅ v1.0 | S | ⚡ | Sidebar slider (now feeds adaptive threshold base) |
| 95 | Dark/Light Theme Adaptive | 📋 | S | 💤 | Streamlit native theme detection |
| 96 | Persistent Session Storage | 📋 | S | 💤 | `st.session_state` already persists within a session; add `query_params` for shareable URLs |
| 97 | Inline Error Notification Overlays | 📋 | S | ⚡ | `st.toast` for backend drops |
| 98 | System Resource Overhead Graphs | 🚧 next | M | ⚡ | `psutil` CPU/RAM charts under cost metrics |
| 99 | Context History Depth Visualizers | 📋 | M | 💤 | Bar chart of session lengths |
| 100 | Production-Ready Embed Controls | ✅ v1.0 | S | 🔥 | Copy-paste Python snippet at bottom of dashboard |

**Layer 5**: 6 shipped, 2 next-priority, 10 backlog, 1 research.

---

## v1.0 Shipped Summary

**16 of 100 upgrades shipped across all 5 layers:**

| # | Layer | Upgrade | File |
|---|-------|---------|------|
| 1 | ML | Adaptive Boundary Calibration | `router.py` → `AdaptiveThreshold` |
| 15 | ML | Adversarial Input Rejector | `router.py` → `AdversarialInputRejector` |
| 21 | Eval | AST Depth Check | `router.py` → `ResponseEvaluator._ast_depth` |
| 32 | Eval | Levenshtein Deduplicator | `router.py` → `ResponseEvaluator._parrot_check` |
| 33 | Eval | Token Density Variance | `router.py` → `ResponseEvaluator._token_density_ok` |
| 41 | Perf | Exponential Backoff + Full Jitter | `router.py` → `_execute_remote_request` |
| 42 | Perf | Circuit Breaker | `router.py` → `CircuitBreaker` |
| 45 | Perf | Thread-Safe Atomic Metrics | `router.py` → `_lock` around all metric mutations |
| 47 | Perf | HTTP Connection Pooling | `router.py` → `_http_session` (`requests.Session`) |
| 53 | Perf | Dead-Letter Queue | `router.py` → `DeadLetterQueue` |
| 68 | Infra | Stateless Request Routing | `router.py` → no per-request state |
| 73 | Infra | Token Cost Budgeting Caps | `router.py` → `monthly_budget_usd` |
| 76 | Infra | Telemetry Trace IDs | `router.py` → `_gen_trace_id` / `QueryRecord.trace_id` |
| 84 | UI | Historical Log Search Filter | `dashboard.py` → expander with 5 filter dimensions |
| 93 | UI | Latency Histogram | `dashboard.py` → binned distribution with p50/p95 |
| 100 | UI | Production Embed Snippet | `dashboard.py` → copy-paste code block |

Plus four core UX features shipped as part of the v1.0 baseline: #82 (feature explainer), #85 (live traffic toggle), #88 (mode badge), #94 (threshold slider).

---

## Next-Priority Queue (v1.1)

The 13 🚧 next-priority upgrades, ordered by impact:

1. **#2 RL Feedback Loop** — closes the learning loop; biggest ML win
2. **#3 Multi-Model Local Tiers** — 1.5B/8B/remote unlocks real cost savings
3. **#22 JSON Schema Strict Validator** — `jsonschema` package, pre-compiled schemas
4. **#56 Remote Model Array Fallbacks** — backup models on primary 500
5. **#61 Live API Pricing Feed** — accurate cost-saved math
6. **#62 Semantic Memory Cache** — $0 repeat answers in <5ms
7. **#65 Hardware Resource Monitor** — `psutil`-driven routing
8. **#86 PDF Financial Summary Export** — judge-friendly deliverable
9. **#98 System Resource Overhead Graphs** — operational visibility

Estimated effort: ~3 weeks for one engineer to ship all 9.

---

## Research Tier (v2.0+)

The 6 🔬 research upgrades require architectural decisions before scoping:

- **#7** Local embedding similarity (needs model selection: MiniLM vs Snowflake)
- **#26** Streaming partial evaluator (requires Ollama streaming API redesign)
- **#34** Code execution dry-run (needs sandboxed runtime: Docker or Firecracker)
- **#44** Streaming response generator (full async refactor)
- **#81** WebSocket dashboard (Streamlit → FastAPI + React)

---

## How to extend

To claim a backlog upgrade:

1. Pick a row marked 📋 above.
2. Open an issue referencing the upgrade number (e.g. "Implement #29 Language Identification").
3. Implement against the existing architecture — every module follows the same pattern: a standalone class in `router.py`, wired into `SplitLLM.__init__` + `route_query`, with metrics added to `_metrics` and a KPI card in `dashboard.py` if user-facing.
4. Add a test case to the test suite.
5. Update this roadmap: move the row from 📋 to ✅.

The architecture is deliberately modular — each new guardrail / classifier / infrastructure module is a self-contained class with a single `check()` or `current()` method, so adding the next 84 upgrades follows the same shape.
