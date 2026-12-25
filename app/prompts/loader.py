"""Versioned prompt loader.

Prompts live in separate Markdown files under `app/prompts/<agent>/<version>.md`
so prompt changes are reviewable, diffable, and version-controlled independently
from Python orchestration code (Portfolio 02 Section 3 & M1).
"""

from __future__ import annotations

from functools import lru_cache

from app.config import PROMPT_LEAK_CANARY, PROMPTS_DIR


@lru_cache(maxsize=32)
def load_prompt(agent_name: str, version: str = "v1") -> str:
    """Load a versioned system prompt and inject the leak-detection canary."""
    path = PROMPTS_DIR / agent_name / f"{version}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    return text.replace("{{CANARY}}", PROMPT_LEAK_CANARY)
