"""Minimal writer and revision agents for the X-Co pipeline."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

from xco.prompting import format_prompt


class LeadWriter:
    """Generate candidate story segments from scene goals and memory context."""

    def __init__(self, llm, prompt_name: str = "lead_writer"):
        self.llm = llm
        self.prompt_name = prompt_name

    def generate(self, scene_goal: str, context: dict, task_spec: dict) -> str:
        """Generate one candidate story segment."""

        prompt = format_prompt(
            self.prompt_name,
            task_spec=task_spec,
            scene_goal=scene_goal,
            recent_text=context.get("recent_text", []),
            retrieved_memory=context.get("retrieved_memory", []),
            symbolic_state=context.get("symbolic_state", {}),
        )
        return self.llm.complete(prompt).strip()


class RevisionAgent:
    """Revise candidate text after consistency violations."""

    def __init__(self, llm, prompt_name: str = "revision_agent"):
        self.llm = llm
        self.prompt_name = prompt_name

    def revise(
        self,
        candidate_text: str,
        violations: list,
        context: dict,
        task_spec: dict,
        scene_goal: str | None = None,
    ) -> str:
        """Revise a candidate segment to fix listed violations."""

        prompt = format_prompt(
            self.prompt_name,
            task_spec=task_spec,
            scene_goal=scene_goal,
            candidate_text=candidate_text,
            violations=[_to_jsonable(violation) for violation in violations],
            recent_text=context.get("recent_text", []),
            retrieved_memory=context.get("retrieved_memory", []),
            symbolic_state=context.get("symbolic_state", {}),
        )
        return self.llm.complete(prompt).strip()


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    return value
