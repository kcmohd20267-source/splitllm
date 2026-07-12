"""Orchestrator — coordinates agents, manages tasks, tracks progress."""
import asyncio
import logging
import time
import uuid
from enum import Enum
from typing import Any, Optional, List, Dict
from dataclasses import dataclass, field

logger = logging.getLogger("splitllm.agents.orchestrator")


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AgentRole(str, Enum):
    MASTER = "master"
    ARCHITECT = "architect"
    RESEARCHER = "researcher"
    CODER = "coder"
    DEBUGGER = "debugger"
    TESTER = "tester"
    SECURITY = "security"
    OPTIMIZER = "optimizer"
    REVIEWER = "reviewer"


@dataclass
class Task:
    id: str = field(default_factory=lambda: f"task-{uuid.uuid4().hex[:8]}")
    goal: str = ""
    description: str = ""
    status: TaskStatus = TaskStatus.PENDING
    assigned_agent: Optional[AgentRole] = None
    parent_task_id: Optional[str] = None
    subtasks: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    progress: float = 0.0
    priority: int = 5
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "goal": self.goal, "description": self.description,
            "status": self.status.value,
            "assigned_agent": self.assigned_agent.value if self.assigned_agent else None,
            "progress": self.progress, "priority": self.priority,
            "created_at": self.created_at, "updated_at": self.updated_at,
            "result": self.result, "error": self.error,
        }


class Orchestrator:
    """Manages agent lifecycle and task execution. Each agent uses SplitLLM routing."""

    def __init__(self):
        self.tasks: Dict[str, Task] = {}
        self.agents: Dict[AgentRole, Any] = {}
        self._running = False

    def register_agent(self, role: AgentRole, agent_instance: Any) -> None:
        self.agents[role] = agent_instance
        logger.info(f"Registered agent: {role.value}")

    def register_all(self, router=None) -> None:
        """Register all 9 agents with the given router."""
        from .master import MasterAgent
        from .architect import ArchitectAgent
        from .coder import CodingAgent
        from .debugger import DebuggerAgent
        from .tester import TesterAgent
        from .security import SecurityAgent
        from .optimizer import OptimizerAgent
        from .reviewer import ReviewerAgent
        from .researcher import ResearcherAgent

        self.register_agent(AgentRole.MASTER, MasterAgent(router=router))
        self.register_agent(AgentRole.ARCHITECT, ArchitectAgent(router=router))
        self.register_agent(AgentRole.CODER, CodingAgent(router=router))
        self.register_agent(AgentRole.DEBUGGER, DebuggerAgent(router=router))
        self.register_agent(AgentRole.TESTER, TesterAgent(router=router))
        self.register_agent(AgentRole.SECURITY, SecurityAgent(router=router))
        self.register_agent(AgentRole.OPTIMIZER, OptimizerAgent(router=router))
        self.register_agent(AgentRole.REVIEWER, ReviewerAgent(router=router))
        self.register_agent(AgentRole.RESEARCHER, ResearcherAgent(router=router))

    async def create_task(self, goal: str, description: str = "", priority: int = 5) -> Task:
        task = Task(goal=goal, description=description, priority=priority)
        self.tasks[task.id] = task
        return task

    async def execute_task(self, task_id: str) -> Any:
        task = self.tasks.get(task_id)
        if not task:
            raise ValueError(f"Task {task_id} not found")

        task.status = TaskStatus.IN_PROGRESS
        task.updated_at = time.time()

        try:
            master = self.agents.get(AgentRole.MASTER)
            if not master:
                raise RuntimeError("Master agent not registered")

            from .base import AgentContext
            ctx = AgentContext(task_id=task.id, goal=task.goal)
            result = await asyncio.wait_for(master.execute(ctx), timeout=300.0)

            task.status = TaskStatus.COMPLETED
            task.result = result
            task.progress = 1.0
            return result

        except asyncio.TimeoutError:
            task.status = TaskStatus.FAILED
            task.error = "Task execution timed out"
            raise
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            raise

    def list_tasks(self, status: Optional[TaskStatus] = None, limit: int = 50) -> List[dict]:
        tasks = [t.to_dict() for t in self.tasks.values()]
        if status:
            tasks = [t for t in tasks if t["status"] == status.value]
        tasks.sort(key=lambda t: (t["priority"], -t["created_at"]))
        return tasks[:limit]

    def get_status(self) -> dict:
        return {
            "total_tasks": len(self.tasks),
            "pending": sum(1 for t in self.tasks.values() if t.status == TaskStatus.PENDING),
            "in_progress": sum(1 for t in self.tasks.values() if t.status == TaskStatus.IN_PROGRESS),
            "completed": sum(1 for t in self.tasks.values() if t.status == TaskStatus.COMPLETED),
            "failed": sum(1 for t in self.tasks.values() if t.status == TaskStatus.FAILED),
            "agents_online": len(self.agents),
        }


orchestrator = Orchestrator()
