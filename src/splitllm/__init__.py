"""
SplitLLM v2.0 — AI Operating System for LLM routing.

Routes queries across a multi-model registry (TinyLlama / Phi / Qwen / Llama /
Gemma locally; GPT-4o / Claude / Fireworks remotely) using a multi-factor AI
router that considers reasoning depth, code intensity, latency sensitivity,
GPU load, cost, budget, and per-model confidence learned from feedback.

AMD ROCm acceleration is auto-detected and used when available; the dashboard
shows live GPU utilization and a CPU-vs-GPU benchmark.

Quick start:
    from splitllm import SplitLLM
    router = SplitLLM(fireworks_api_key="fw-...")
    response, record = router.route_query("explain transformers")
    router.feedback.record(record.model_used, "explain transformers", accepted=True)

CLI:
    splitllm route "explain transformers"
    splitllm profile "explain transformers"   # reasoning profiler
    splitllm benchmark                        # CPU vs AMD GPU
    splitllm serve --host 0.0.0.0 --port 8000
    splitllm dashboard
"""

from splitllm.classifier import (
    ComplexityClassifier,
    ComplexityFeatures,
)
from splitllm.evaluator import (
    ResponseEvaluator,
    EvalResult,
)
from splitllm.breaker import CircuitBreaker
from splitllm.budget import AdaptiveThreshold
from splitllm.telemetry import DeadLetterQueue, gen_trace_id
from splitllm.router import (
    SplitLLM,
    QueryRecord,
    AdversarialInputRejector,
)
from splitllm.models import REGISTRY, ModelInfo, get_model, list_models
from splitllm.profiler import ReasoningProfiler, QueryProfile
from splitllm.feedback import FeedbackLoop, FeedbackEvent
from splitllm.amd_rocm import AMDGPUManager, get_gpu_manager, run_benchmark, BenchmarkResult

# v3.0 — Router Brain, Self-Verification, Adaptive Learning
from splitllm.brain import RouterBrain, BrainDecision, TaskAnalysis, DifficultyEstimate, RiskAssessment
from splitllm.verifier import VerifierAgent, VerificationResult
from splitllm.adaptive import AdaptiveBandit, ModelStats

# Multi-agent system (from ACT-II merger)
from splitllm.agents import (
    BaseAgent, AgentMessage, AgentContext,
    MasterAgent, ArchitectAgent, CodingAgent, DebuggerAgent,
    TesterAgent, SecurityAgent, OptimizerAgent, ReviewerAgent,
    ResearcherAgent,
    Orchestrator, AgentRole, Task, TaskStatus, orchestrator,
)

# Learning memory + Multi-Model Council
from splitllm.memory import ModelBrainDatabase, ModelOutcome, ModelPerformanceSummary
from splitllm.council import MultiModelCouncil, CouncilVote, CouncilDecision

__version__ = "2.0.0"
__all__ = [
    # router core
    "SplitLLM",
    "QueryRecord",
    "AdversarialInputRejector",
    # classifier
    "ComplexityClassifier",
    "ComplexityFeatures",
    # evaluator
    "ResponseEvaluator",
    "EvalResult",
    # infrastructure
    "CircuitBreaker",
    "AdaptiveThreshold",
    "DeadLetterQueue",
    "gen_trace_id",
    # v2.0 additions
    "REGISTRY",
    "ModelInfo",
    "get_model",
    "list_models",
    "ReasoningProfiler",
    "QueryProfile",
    "FeedbackLoop",
    "FeedbackEvent",
    "AMDGPUManager",
    "get_gpu_manager",
    "run_benchmark",
    "BenchmarkResult",
    # v3.0 — Router Brain, Verifier, Adaptive Learning
    "RouterBrain",
    "BrainDecision",
    "TaskAnalysis",
    "DifficultyEstimate",
    "RiskAssessment",
    "VerifierAgent",
    "VerificationResult",
    "AdaptiveBandit",
    "ModelStats",
    "__version__",
]
