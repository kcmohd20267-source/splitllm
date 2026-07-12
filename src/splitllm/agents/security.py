"""Security Agent — performs security audits using SplitLLM routing."""
from .base import BaseAgent, AgentContext
from typing import Any

class SecurityAgent(BaseAgent):
    def __init__(self, router=None):
        super().__init__(name="Security", description="Performs security audits", router=router)

    async def execute(self, context: AgentContext) -> Any:
        goal = context.goal
        self.add_message("assistant", f"Security audit: {goal}")
        audit = await self.think(
            f"You are a security expert. Perform a security audit of: {goal}. "
            f"Check for: injection vulnerabilities, auth issues, data exposure, and OWASP top 10."
        )
        return {"agent": "Security", "audit": audit}
