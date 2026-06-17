"""Dataclass schemas for symbolic story events and consistency violations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class StateDelta:
    """A single state change caused by a story event."""

    entity: str
    attribute: str
    value: Any


@dataclass(slots=True)
class Event:
    """An atomic story event used to update and validate story state."""

    event_id: str
    time: int
    actor: str | None
    action: str
    patient: str | None = None
    object: str | None = None
    location: str | None = None
    state_deltas: list[StateDelta] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Violation:
    """A structured consistency failure returned by the checker."""

    type: str
    message: str
    evidence: dict[str, Any]
    suggestion: str
