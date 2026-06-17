"""Symbolic story state graph with last-write-wins state resolution."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from xco.schemas import Event


class StoryStateGraph:
    """Stores entities, events, state history, and world rules for a story."""

    def __init__(self) -> None:
        self.entities: dict[str, dict[str, Any]] = {}
        self.events: list[Event] = []
        self.state_history: list[dict[str, Any]] = []
        self.rules: list[dict[str, Any]] = []

    def add_entity(
        self,
        entity_id: str,
        entity_type: str,
        attrs: dict[str, Any] | None = None,
    ) -> None:
        """Add an entity such as a character, object, or location."""

        self.entities[entity_id] = {
            "type": entity_type,
            "attrs": dict(attrs or {}),
        }

    def add_rule(
        self,
        rule_id: str,
        description: str,
        rule_type: str = "world_rule",
        params: dict[str, Any] | None = None,
    ) -> None:
        """Add a symbolic world rule."""

        self.rules.append(
            {
                "id": rule_id,
                "description": description,
                "type": rule_type,
                "params": dict(params or {}),
            }
        )

    def apply_event(self, event: Event) -> None:
        """Commit an event and its state deltas to the graph."""

        self.events.append(event)
        for delta in event.state_deltas:
            self.state_history.append(
                {
                    "time": event.time,
                    "event_id": event.event_id,
                    "entity": delta.entity,
                    "attribute": delta.attribute,
                    "value": delta.value,
                }
            )

    def get_state(self, entity: str, attribute: str, default: Any = None) -> Any:
        """Resolve current entity state with last-write-wins semantics."""

        latest_record: dict[str, Any] | None = None
        latest_index = -1
        for index, record in enumerate(self.state_history):
            if record["entity"] == entity and record["attribute"] == attribute:
                if latest_record is None:
                    latest_record = record
                    latest_index = index
                    continue
                if (record["time"], index) >= (latest_record["time"], latest_index):
                    latest_record = record
                    latest_index = index

        if latest_record is not None:
            return latest_record["value"]

        entity_record = self.entities.get(entity)
        if entity_record is None:
            return default
        return entity_record.get("attrs", {}).get(attribute, default)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return the current state of every entity."""

        result: dict[str, dict[str, Any]] = {}
        for entity_id, entity_record in self.entities.items():
            attrs = deepcopy(entity_record.get("attrs", {}))
            result[entity_id] = {"type": entity_record["type"], **attrs}

        for record in sorted(
            enumerate(self.state_history),
            key=lambda pair: (pair[1]["time"], pair[0]),
        ):
            history_record = record[1]
            entity_id = history_record["entity"]
            if entity_id not in result:
                result[entity_id] = {"type": "unknown"}
            result[entity_id][history_record["attribute"]] = history_record["value"]

        return result

    def linearize(self) -> str:
        """Render current graph state as a readable string for future prompts."""

        snapshot = self.snapshot()
        type_labels = {
            "character": "Characters",
            "object": "Objects",
            "location": "Locations",
        }
        lines: list[str] = []

        for entity_type, label in type_labels.items():
            entries = [
                (entity_id, state)
                for entity_id, state in snapshot.items()
                if state.get("type") == entity_type
            ]
            if not entries:
                continue
            lines.append(f"{label}:")
            for entity_id, state in sorted(entries):
                attrs = [
                    f"{key}={value}"
                    for key, value in state.items()
                    if key != "type"
                ]
                suffix = ", ".join(attrs) if attrs else "no_attrs"
                lines.append(f"- {entity_id}: {suffix}")

        other_entries = [
            (entity_id, state)
            for entity_id, state in snapshot.items()
            if state.get("type") not in type_labels
        ]
        if other_entries:
            lines.append("Other Entities:")
            for entity_id, state in sorted(other_entries):
                attrs = [
                    f"{key}={value}"
                    for key, value in state.items()
                    if key != "type"
                ]
                suffix = ", ".join(attrs) if attrs else "no_attrs"
                lines.append(f"- {entity_id}: {suffix}")

        if self.rules:
            lines.append("Rules:")
            for rule in self.rules:
                lines.append(f"- {rule['id']}: {rule['description']}")

        return "\n".join(lines)
