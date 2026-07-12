"""Researcher Agent — gathers and analyzes information using SplitLLM routing."""
from .base import BaseAgent, AgentContext
from typing import Any

class ResearcherAgent(BaseAgent):
    def __init__(self, router=None):
        super().__init__(name="Researcher", description="Gathers and analyzes information", router=router)

    async def execute(self, context: AgentContext) -> Any:
        goal = context.goal
        self.add_message("assistant", f"Researching: {goal}")
        research = await self.think(
            f"You are a research analyst. Research this topic thoroughly: {goal}. "
            f"Include: background, current state, key findings, and recommendations."
        )
        return {"agent": "Researcher", "research": research}
