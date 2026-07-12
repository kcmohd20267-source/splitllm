"""
Multi-agent system for SplitLLM 2.0.

Each agent uses the SplitLLM Router Brain to pick the optimal model for every
task — the Architect might use 70B for complex design, while the Researcher
uses 8B for simple lookups. The adaptive bandit learns which model works best
for each agent role over time.
"""
from splitllm.agents.base import BaseAgent, AgentMessage, AgentContext
from splitllm.agents.master import MasterAgent
from splitllm.agents.architect import ArchitectAgent
from splitllm.agents.coder import CodingAgent
from splitllm.agents.debugger import DebuggerAgent
from splitllm.agents.tester import TesterAgent
from splitllm.agents.security import SecurityAgent
from splitllm.agents.optimizer import OptimizerAgent
from splitllm.agents.reviewer import ReviewerAgent
from splitllm.agents.researcher import ResearcherAgent
from splitllm.agents.orchestrator import Orchestrator, AgentRole, Task, TaskStatus, orchestrator

__all__ = [
    "BaseAgent", "AgentMessage", "AgentContext",
    "MasterAgent", "ArchitectAgent", "CodingAgent", "DebuggerAgent",
    "TesterAgent", "SecurityAgent", "OptimizerAgent", "ReviewerAgent",
    "ResearcherAgent",
    "Orchestrator", "AgentRole", "Task", "TaskStatus", "orchestrator",
]
