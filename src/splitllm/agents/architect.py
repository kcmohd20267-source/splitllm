"""Architect Agent — designs system architecture using SplitLLM routing."""
from .base import BaseAgent, AgentContext
from typing import Any

class ArchitectAgent(BaseAgent):
    def __init__(self, router=None):
        super().__init__(name="Architect", description="Designs system architecture", router=router)

    async def execute(self, context: AgentContext) -> Any:
        goal = context.goal
        self.add_message("assistant", f"Designing architecture for: {goal}")
        design = await self.think(
            f"You are a senior software architect. Design the architecture for: {goal}. "
            f"Include: components, data flow, technology stack, scalability considerations, and key design decisions."
        )
        return {"agent": "Architect", "design": design}
