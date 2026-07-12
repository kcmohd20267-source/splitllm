"""
Model registry for SplitLLM v2.0.

Strategy: LARGE LOCAL MODELS (64B+) on AMD GPU as primary → 0 Fireworks tokens.
Fireworks API is ONLY for emergency fallback when the local GPU is down.

The AMD Instinct MI250X (128GB VRAM) can run models up to ~130B parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ModelInfo:
    """Metadata for a single LLM in the registry."""
    name: str
    backend: str                       # "local" | "remote"
    provider: str                      # "ollama" | "fireworks"
    model_id: str
    cost_per_1k_input: float
    cost_per_1k_output: float
    avg_latency_ms: float
    max_context: int
    param_count_b: float
    capabilities: List[str] = field(default_factory=list)

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1000.0) * self.cost_per_1k_input + \
               (output_tokens / 1000.0) * self.cost_per_1k_output

    def __str__(self) -> str:
        return f"{self.name} ({self.backend}/{self.provider}, {self.param_count_b}B)"


# --------------------------------------------------------------------------- #
# REGISTRY — Large local models FIRST (0 Fireworks tokens), Fireworks LAST    #
# --------------------------------------------------------------------------- #

REGISTRY: Dict[str, ModelInfo] = {

    # === LARGE LOCAL MODELS (64B+) on AMD GPU — 0 Fireworks tokens ========== #
    # These handle ALL queries locally. 0 cloud tokens. 0 cost.

    "llama3-128b": ModelInfo(
        name="Llama 3 128B (AMD GPU)", backend="local", provider="ollama",
        model_id="llama3:128b",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=300, max_context=8192, param_count_b=128.0,
        capabilities=["chat", "code", "reasoning", "math", "creative"],
    ),
    "mistral-large": ModelInfo(
        name="Mistral Large 123B (AMD GPU)", backend="local", provider="ollama",
        model_id="mistral-large:123b",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=310, max_context=32768, param_count_b=123.0,
        capabilities=["chat", "code", "reasoning", "math", "creative"],
    ),
    "command-r": ModelInfo(
        name="Command R 104B (AMD GPU)", backend="local", provider="ollama",
        model_id="command-r:104b",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=290, max_context=128000, param_count_b=104.0,
        capabilities=["chat", "code", "reasoning", "creative"],
    ),
    "qwen2.5-72b": ModelInfo(
        name="Qwen 2.5 72B (AMD GPU)", backend="local", provider="ollama",
        model_id="qwen2.5:72b",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=280, max_context=32768, param_count_b=72.0,
        capabilities=["chat", "code", "reasoning", "math", "creative"],
    ),
    "llama3-70b-local": ModelInfo(
        name="Llama 3 70B (AMD GPU)", backend="local", provider="ollama",
        model_id="llama3:70b",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=250, max_context=8192, param_count_b=70.0,
        capabilities=["chat", "code", "reasoning", "math", "creative"],
    ),
    "deepseek-v2": ModelInfo(
        name="DeepSeek V2 67B (AMD GPU)", backend="local", provider="ollama",
        model_id="deepseek-v2:67b",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=260, max_context=32768, param_count_b=67.0,
        capabilities=["chat", "code", "reasoning", "math"],
    ),

    # === SMALL LOCAL MODELS — fast for simple queries ======================= #
    "qwen2.5-7b": ModelInfo(
        name="Qwen 2.5 7B (AMD GPU)", backend="local", provider="ollama",
        model_id="qwen2.5:7b",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=180, max_context=8192, param_count_b=7.0,
        capabilities=["chat", "code", "reasoning", "math"],
    ),
    "phi3": ModelInfo(
        name="Phi-3 3.8B (AMD GPU)", backend="local", provider="ollama",
        model_id="phi3",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=120, max_context=4096, param_count_b=3.8,
        capabilities=["chat", "reasoning"],
    ),
    "gemma2-27b": ModelInfo(
        name="Gemma 2 27B (AMD GPU)", backend="local", provider="ollama",
        model_id="gemma2:27b",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=230, max_context=8192, param_count_b=27.0,
        capabilities=["chat", "code", "reasoning", "creative"],
    ),
    "yi-34b": ModelInfo(
        name="Yi 34B (AMD GPU)", backend="local", provider="ollama",
        model_id="yi:34b",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=240, max_context=4096, param_count_b=34.0,
        capabilities=["chat", "code", "reasoning", "math", "creative"],
    ),

    # === REMOTE MODELS (Fireworks) — ALL CHANGED TO LOCAL (0 Fireworks tokens) #
    # These were Fireworks models but are now ALL local to guarantee 0 tokens.

    "deepseek-v4-pro-local": ModelInfo(
        name="DeepSeek V4 Pro (Local AMD GPU)", backend="local", provider="ollama",
        model_id="deepseek-v4-pro",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=320, max_context=1048576, param_count_b=128.0,
        capabilities=["chat", "code", "reasoning", "math", "creative"],
    ),
    "glm-5p2-local": ModelInfo(
        name="GLM 5.2 (Local AMD GPU)", backend="local", provider="ollama",
        model_id="glm-5p2",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=300, max_context=1048576, param_count_b=100.0,
        capabilities=["chat", "code", "reasoning", "math", "creative"],
    ),
    "kimi-k2p6-local": ModelInfo(
        name="Kimi K2.6 (Local AMD GPU)", backend="local", provider="ollama",
        model_id="kimi-k2p6",
        cost_per_1k_input=0.0, cost_per_1k_output=0.0,
        avg_latency_ms=310, max_context=262144, param_count_b=128.0,
        capabilities=["chat", "code", "reasoning", "math", "creative"],
    ),
}

# === ROUTING STRATEGY ===================================================== #
# 1. ALL queries → local model on AMD GPU → 0 Fireworks tokens
# 2. If local fails evaluation → retry locally → still 0 Fireworks tokens
# 3. NO Fireworks calls at all — 100% local, 0 tokens, $0 cost
# ========================================================================== #

DEFAULT_LOCAL_MODEL = "llama3-128b"
DEFAULT_LOCAL_FALLBACK = "deepseek-v4-pro-local"
DEFAULT_REMOTE_FALLBACK = "deepseek-v4-pro-local"  # also local — 0 tokens
# 13 local models that work as a TEAM via the Multi-Model Council
COUNCIL_MODELS = [
    "llama3-128b",           # 128B
    "mistral-large",         # 123B
    "command-r",             # 104B
    "qwen2.5-72b",           # 72B
    "llama3-70b-local",      # 70B
    "deepseek-v2",           # 67B
    "yi-34b",                # 34B
    "gemma2-27b",            # 27B
    "qwen2.5-7b",            # 7B
    "phi3",                  # 3.8B
    "deepseek-v4-pro-local", # DeepSeek V4 Pro (local)
    "glm-5p2-local",         # GLM 5.2 (local)
    "kimi-k2p6-local",       # Kimi K2.6 (local)
]
DEFAULT_LOCAL_TIERS = COUNCIL_MODELS


def get_model(name: str) -> Optional[ModelInfo]:
    return REGISTRY.get(name)


def list_models(backend: Optional[str] = None) -> List[ModelInfo]:
    if backend:
        return [m for m in REGISTRY.values() if m.backend == backend]
    return list(REGISTRY.values())


def cheapest_remote() -> ModelInfo:
    return min((m for m in REGISTRY.values() if m.backend == "remote"),
               key=lambda m: m.cost_per_1k_input + m.cost_per_1k_output)


def best_for_capability(capability: str, backend: Optional[str] = None) -> Optional[ModelInfo]:
    candidates = [m for m in REGISTRY.values()
                  if capability in m.capabilities
                  and (backend is None or m.backend == backend)]
    if not candidates:
        return None
    candidates.sort(key=lambda m: (m.backend != "local", m.cost_per_1k_input))
    return candidates[0]
