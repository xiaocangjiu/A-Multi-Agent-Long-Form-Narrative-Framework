"""LLM-backed event extraction for symbolic story events."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from xco.llm import BaseLLM
from xco.schemas import Event, StateDelta
from xco.state_graph import StoryStateGraph


PROMPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "prompts"
    / "archivist_event_extractor.txt"
)


class EventExtractor:
    """Extract structured events from text with an LLM."""

    def __init__(
        self,
        llm: BaseLLM,
        prompt_path: str | Path = PROMPT_PATH,
    ) -> None:
        self.llm = llm
        self.prompt_path = Path(prompt_path)

    def extract(
        self,
        text: str,
        graph: StoryStateGraph,
        task_spec: dict[str, Any] | None = None,
    ) -> list[Event]:
        """Extract events from text using graph state and task metadata."""

        prompt = self.build_prompt(text, graph, task_spec or {})
        raw_output = self.llm.complete(prompt)
        return self.parse_events(raw_output)

    def build_prompt(
        self,
        text: str,
        graph: StoryStateGraph,
        task_spec: dict[str, Any],
    ) -> str:
        """Fill the archivist event extraction prompt template."""

        template = self.prompt_path.read_text(encoding="utf-8")
        task_spec_text = json.dumps(task_spec, indent=2, ensure_ascii=False)
        current_state = graph.linearize() or "No known state."
        return (
            template.replace("{{TASK_SPEC}}", task_spec_text)
            .replace("{{CURRENT_STATE}}", current_state)
            .replace("{{TEXT}}", text)
        )

    def parse_events(self, raw_output: str) -> list[Event]:
        """Parse a raw LLM response into Event dataclasses."""

        try:
            payload = _parse_json_object(raw_output)
            raw_events = payload["events"]
            if not isinstance(raw_events, list):
                raise TypeError("events must be a list")
            return [_event_from_dict(item) for item in raw_events]
        except Exception as exc:
            raise ValueError(
                "Failed to parse EventExtractor output. "
                f"Raw output: {raw_output}"
            ) from exc


class VLLMEventExtractor(EventExtractor):
    """Named event-extraction path used by local vLLM evaluations."""


def _strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_json_object(raw_output: str) -> dict[str, Any]:
    stripped = _strip_markdown_fence(raw_output)
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        payload = json.loads(stripped[start : end + 1])

    if not isinstance(payload, dict):
        raise TypeError("top-level output must be a JSON object")
    return payload


def _event_from_dict(data: Any) -> Event:
    if not isinstance(data, dict):
        raise TypeError("event must be a JSON object")

    state_deltas = data.get("state_deltas", [])
    if not isinstance(state_deltas, list):
        raise TypeError("state_deltas must be a list")

    return Event(
        event_id=str(data["event_id"]),
        time=int(data["time"]),
        actor=_optional_str(data.get("actor")),
        action=str(data["action"]),
        patient=_optional_str(data.get("patient")),
        object=_optional_str(data.get("object")),
        location=_optional_str(data.get("location")),
        state_deltas=[_state_delta_from_dict(item) for item in state_deltas],
        metadata=_metadata_from_value(data.get("metadata", {})),
    )


def _state_delta_from_dict(data: Any) -> StateDelta:
    if is_dataclass(data):
        data = asdict(data)
    if not isinstance(data, dict):
        raise TypeError("state_delta must be a JSON object")
    return StateDelta(
        entity=str(data["entity"]),
        attribute=str(data["attribute"]),
        value=data.get("value"),
    )


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _metadata_from_value(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError("metadata must be an object")
    return value
