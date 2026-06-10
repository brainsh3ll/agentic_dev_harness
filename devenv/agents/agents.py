"""
devenv/agents/agents.py

Builder agents. Each agent LOADS ITS SKILL FROM DISK INTO ITS SYSTEM PROMPT on
construction (self.system_prompt), then drives the selected model backend with
that prompt. The authoring/test agents reach the build toolchain through a REAL
MCP client (separate server process, stdio JSON-RPC).

Backend is injected (AI-first selection happens once in build.py), so every
agent reports the same backend label and the output is unambiguous about whether
a live model or the offline stub produced each artifact.
"""

from devenv.mcp.client import client_factory
from devenv.skills.loader import load_skill


class _SkilledAgent:
    """Base: load a named skill into this agent's system prompt."""
    SKILL = None

    def __init__(self, backend):
        self.backend = backend
        self.skill = load_skill(self.SKILL)
        self.system_prompt = self.skill.render_system()  # <- skill loaded into system prompt

    def loaded(self):
        return f"{type(self).__name__} loaded skill '{self.skill.name}' v{self.skill.version}"


class PlannerAgent(_SkilledAgent):
    SKILL = "plan_build"

    def run(self, spec: dict) -> list:
        out = self.backend.generate(self.system_prompt, {"spec": spec}, skill_name=self.SKILL)
        return out["steps"]


class AuthorAgent(_SkilledAgent):
    SKILL = "author_artifact"

    def __init__(self, backend, mcp_factory):
        super().__init__(backend)
        self.mcp_factory = mcp_factory

    def run(self, step: dict, spec: dict) -> dict:
        out = self.backend.generate(
            self.system_prompt,
            {"spec": spec, "artifact": step["artifact"], "target_path": step["target_path"]},
            skill_name=self.SKILL,
        )
        # Write through a real MCP connection (own server process => thread-safe).
        with self.mcp_factory() as mcp:
            mcp.call("write_file", {"path": out["path"], "content": out["content"]})
        return {"artifact": step["artifact"], "path": out["path"],
                "content": out["content"], "agent": step["agent"]}


class ReviewAgent(_SkilledAgent):
    SKILL = "review_artifact"

    def run(self, authored: dict) -> dict:
        review = self.backend.generate(
            self.system_prompt,
            {"artifact": authored["artifact"], "content": authored["content"]},
            skill_name=self.SKILL,
        )
        review["artifact"] = authored["artifact"]
        return review


class TestRunnerAgent:
    """No skill: just drives the MCP run_tests tool on the generated package."""

    def __init__(self, mcp_factory):
        self.mcp_factory = mcp_factory

    def run(self, target="c2_detector/test_engine.py") -> dict:
        with self.mcp_factory() as mcp:
            return mcp.call("run_tests", {"target": target})
