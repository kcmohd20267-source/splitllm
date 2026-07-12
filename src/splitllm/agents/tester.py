"""Tester Agent — writes comprehensive tests using SplitLLM routing."""
from .base import BaseAgent, AgentContext
from typing import Any

class TesterAgent(BaseAgent):
    def __init__(self, router=None):
        super().__init__(name="Tester", description="Writes comprehensive tests", router=router)

    async def execute(self, context: AgentContext) -> Any:
        goal = context.goal
        self.add_message("assistant", f"Writing tests for: {goal}")
        tests = await self.think(
            f"You are a QA engineer. Write comprehensive unit tests for: {goal}. "
            f"Include: edge cases, error cases, and integration scenarios."
        )
        return {"agent": "Tester", "tests": tests}
