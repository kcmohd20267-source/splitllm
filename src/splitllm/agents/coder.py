"""Coding Agent — generates production-quality code using SplitLLM routing."""
from .base import BaseAgent, AgentContext
from typing import Any

class CodingAgent(BaseAgent):
    def __init__(self, router=None):
        super().__init__(name="Coder", description="Generates production-quality code", router=router)

    async def execute(self, context: AgentContext) -> Any:
        goal = context.goal
        self.add_message("assistant", f"Implementing: {goal}")
        code = await self.think(
            f"You are a senior software engineer. Write production-quality code for: {goal}. "
            f"Include type hints, error handling, logging, and docstrings."
        )
        return {"agent": "Coder", "code": code}
