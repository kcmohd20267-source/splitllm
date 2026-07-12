"""Debugger Agent — identifies and fixes bugs using SplitLLM routing."""
from .base import BaseAgent, AgentContext
from typing import Any

class DebuggerAgent(BaseAgent):
    def __init__(self, router=None):
        super().__init__(name="Debugger", description="Identifies and fixes bugs", router=router)

    async def execute(self, context: AgentContext) -> Any:
        goal = context.goal
        self.add_message("assistant", f"Debugging: {goal}")
        analysis = await self.think(
            f"You are a debugging expert. Analyze this issue and identify the root cause: {goal}. "
            f"Provide: root cause analysis, fix recommendation, and prevention strategies."
        )
        return {"agent": "Debugger", "analysis": analysis}
