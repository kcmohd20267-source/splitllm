"""Base Agent — foundation for all specialized agents. Uses SplitLLM router for LLM calls."""
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, List

logger = logging.getLogger("splitllm.agents")


@dataclass
class AgentMessage:
    id: str = field(default_factory=lambda: f"msg-{uuid.uuid4().hex[:8]}")
    role: str = "assistant"
    content: str = ""
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)


@dataclass
class AgentContext:
    task_id: str
    goal: str
    conversation_history: List[AgentMessage] = field(default_factory=list)
    workspace_path: str = ""
    memory_context: List[str] = field(default_factory=list)


class BaseAgent(ABC):
    """Base class. Each agent's `think()` routes through SplitLLM's Router Brain."""

    def __init__(self, name: str, description: str = "", router=None):
        self.name = name
        self.description = description
        self.router = router
        self._conversation: List[AgentMessage] = []

    @abstractmethod
    async def execute(self, context: AgentContext) -> Any:
        pass

    async def think(self, prompt: str) -> str:
        """Route a thought through SplitLLM — picks the optimal model automatically."""
        if self.router is None:
            return f"[{self.name}]: {prompt} (no router — simulated)"
        try:
            response, record = self.router.route_query(prompt)
            self._conversation.append(AgentMessage(
                role="assistant", content=response,
                metadata={"model": record.model_used, "path": record.path,
                          "latency_ms": record.latency_ms, "cost": record.estimated_cost_usd}
            ))
            return response
        except Exception as e:
            logger.error(f"{self.name} think() failed: {e}")
            return f"[{self.name} error]: {e}"

    def add_message(self, role: str, content: str, **metadata) -> AgentMessage:
        msg = AgentMessage(role=role, content=content, metadata=metadata)
        self._conversation.append(msg)
        return msg

    def get_history(self, limit: int = 50) -> List[AgentMessage]:
        return self._conversation[-limit:]

    def reset(self) -> None:
        self._conversation.clear()
