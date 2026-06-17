"""Prompt loading and formatting helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_prompt(name: str) -> str:
    """Load a prompt template from the prompts directory."""

    path = PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text(encoding="utf-8")


def format_prompt(name: str, **kwargs: Any) -> str:
    """Load a prompt template and replace {{UPPERCASE}} variables."""

    prompt = load_prompt(name)
    for key, value in kwargs.items():
        if isinstance(value, str):
            rendered = value
        else:
            rendered = json.dumps(value, indent=2, ensure_ascii=False)
        prompt = prompt.replace("{{" + key.upper() + "}}", rendered)
    return prompt
