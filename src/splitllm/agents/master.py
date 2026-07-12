"""Master Agent — decomposes goals, delegates to specialists, synthesizes results."""
import logging
from typing import Any, Optional
from .base import BaseAgent, AgentContext
from .orchestrator import AgentRole, Task, TaskStatus, orchestrator

logger = logging.getLogger("splitllm.agents.master")


class MasterAgent(BaseAgent):
    """Coordinates all agents. Understands intent, creates plan, delegates, tracks."""

    def __init__(self, router=None):
        super().__init__(name="Master", description="Orchestrates all agents", router=router)

    async def execute(self, context: AgentContext) -> Any:
        goal = context.goal
        self.add_message("assistant", f"Analyzing goal: {goal}")

        # Step 1: Understand (routes through SplitLLM)
        understanding = await self.think(
            f"Analyze this goal and categorize it as one of: build, fix, refactor, research, test, deploy, secure, general. "
            f"Respond with just the category. Goal: {goal}"
        )
        self.add_message("system", f"Goal understanding: {understanding}")

        # Step 2: Plan
        steps = self._create_plan(goal, understanding)
        self.add_message("system", f"Plan: {len(steps)} steps")

        # Step 3: Delegate
        results = []
        for step in steps:
            self.add_message("assistant", f"Step '{step['id']}': {step['description']} → {step['agent']}")
            try:
                # Route through SplitLLM for this step
                step_result = await self.think(step['prompt'])
                results.append({"step": step['id'], "agent": step['agent'],
                                "status": "completed", "result": step_result})
                self.add_message("system", f"Step '{step['id']}' completed")
            except Exception as e:
                results.append({"step": step['id'], "status": "failed", "error": str(e)})
                self.add_message("system", f"Step '{step['id']}' failed: {e}")

        # Step 4: Synthesize
        summary = await self.think(
            f"Synthesize a summary of these results: {results}"
        )

        return {
            "goal": goal, "understanding": understanding,
            "steps_executed": len(results),
            "successes": sum(1 for r in results if r["status"] == "completed"),
            "failures": sum(1 for r in results if r["status"] == "failed"),
            "summary": summary, "details": results,
            "conversation": [m.content for m in self._conversation],
        }

    def _create_plan(self, goal: str, understanding: str) -> list:
        """Create execution plan based on goal category."""
        u = understanding.lower() if understanding else ""

        if "build" in u or "create" in u or "implement" in u:
            return [
                {"id": "1", "agent": "architect", "description": "Design architecture",
                 "prompt": f"Design the architecture for: {goal}. Include components, data flow, and key decisions."},
                {"id": "2", "agent": "coder", "description": "Implement code",
                 "prompt": f"Write production-quality code for: {goal}. Include type hints and error handling."},
                {"id": "3", "agent": "tester", "description": "Write tests",
                 "prompt": f"Write comprehensive unit tests for: {goal}."},
                {"id": "4", "agent": "reviewer", "description": "Code review",
                 "prompt": f"Review the implementation of: {goal}. Check for bugs, security issues, and best practices."},
            ]
        elif "fix" in u or "bug" in u or "debug" in u:
            return [
                {"id": "1", "agent": "debugger", "description": "Identify root cause",
                 "prompt": f"Analyze this issue and identify the root cause: {goal}"},
                {"id": "2", "agent": "coder", "description": "Implement fix",
                 "prompt": f"Write a fix for this issue: {goal}"},
                {"id": "3", "agent": "tester", "description": "Verify fix",
                 "prompt": f"Write a test that verifies the fix for: {goal}"},
            ]
        elif "research" in u:
            return [
                {"id": "1", "agent": "researcher", "description": "Gather information",
                 "prompt": f"Research this topic thoroughly: {goal}"},
                {"id": "2", "agent": "reviewer", "description": "Synthesize findings",
                 "prompt": f"Synthesize the research findings about: {goal}"},
            ]
        elif "secure" in u:
            return [
                {"id": "1", "agent": "security", "description": "Security audit",
                 "prompt": f"Perform a security audit of: {goal}"},
                {"id": "2", "agent": "coder", "description": "Implement fixes",
                 "prompt": f"Implement security fixes for: {goal}"},
            ]
        elif "optimize" in u or "refactor" in u:
            return [
                {"id": "1", "agent": "optimizer", "description": "Identify optimizations",
                 "prompt": f"Identify optimization opportunities in: {goal}"},
                {"id": "2", "agent": "coder", "description": "Implement optimizations",
                 "prompt": f"Implement the optimizations for: {goal}"},
                {"id": "3", "agent": "tester", "description": "Verify",
                 "prompt": f"Write tests to verify the optimizations for: {goal}"},
            ]
        else:
            return [
                {"id": "1", "agent": "master", "description": "Analyze and respond",
                 "prompt": f"Handle this task: {goal}"},
            ]
