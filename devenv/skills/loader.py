"""
devenv/skills/loader.py

Loads SKILLS from disk and exposes them as objects whose text is composed into a
builder agent's system prompt. A "skill" here is a named, versioned model
capability — its body IS the system prompt the agent loads. Keeping skills as
files (not inline strings) makes them independently editable, versionable, and
auditable, and mirrors how reusable model skills are packaged in production.

File format (devenv/skills/<name>.skill.md):
    ---
    name: <name>
    version: <semver>
    description: <one line>
    ---
    <system prompt body...>
"""

from dataclasses import dataclass
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent


@dataclass
class Skill:
    name: str
    version: str
    description: str
    system_prompt: str
    source_path: str

    def render_system(self) -> str:
        """The text loaded into the agent's system prompt."""
        return self.system_prompt.strip()


def _parse(text: str, path: Path) -> Skill:
    if text.lstrip().startswith("---"):
        _, frontmatter, body = text.split("---", 2)
        meta = {}
        for line in frontmatter.strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        return Skill(meta.get("name", path.stem), meta.get("version", "0"),
                     meta.get("description", ""), body.strip(), str(path))
    return Skill(path.stem, "0", "", text.strip(), str(path))


def load_skill(name: str) -> Skill:
    p = SKILLS_DIR / f"{name}.skill.md"
    if not p.exists():
        raise FileNotFoundError(f"skill '{name}' not found at {p}")
    return _parse(p.read_text(), p)


def list_skills():
    return sorted(p.name[: -len(".skill.md")] for p in SKILLS_DIR.glob("*.skill.md"))
