"""Reviewer Agent — reviews code and synthesizes findings using SplitLLM routing."""
from .base import BaseAgent, AgentContext
from typing import Any

class ReviewerAgent(BaseAgent):
    def __init__(self, router=None):
        super().__init__(name="Reviewer", description="Reviews code and synthesizes findings", router=router)

    async def execute(self, context: AgentContext) -> Any:
        goal = context.goal
        self.add_message("assistant", f"Reviewing: {goal}")
        review = await self.think(
            f"You are a senior code reviewer. Review: {goal}. "
            f"Check for: bugs, code quality, security issues, performance, and best practices."
        )
        return {"agent": "Reviewer", "review": review}
