"""Consistency checker for candidate story events."""

from __future__ import annotations

from copy import deepcopy

from xco.schemas import Event, Violation
from xco.state_graph import StoryStateGraph


class ConsistencyChecker:
    """Checks candidate events against a story state graph without mutation."""

    NON_PHYSICAL_ACTIONS = {
        "mentioned",
        "remembered",
        "dream_appears",
        "flashback",
        "revive",
        "resurrect",
    }
    OWNERSHIP_ACTIONS = {"use", "unlock", "sell", "hide", "destroy", "give"}
    OBJECT_USE_ACTIONS = {"use", "unlock", "give", "hide"}
    PHYSICAL_ACTIONS = {"walk", "attack", "pick_up", "use", "unlock", "hide", "give"}
    TRANSFER_ACTIONS = {"give", "transfer"}

    def check(self, graph: StoryStateGraph, events: list[Event]) -> list[Violation]:
        """Check events in order, simulating temporary state deltas."""

        temp_graph = deepcopy(graph)
        violations: list[Violation] = []

        for event in events:
            violations.extend(self._check_dead_character_action(temp_graph, event))
            violations.extend(self._check_ownership_conflict(temp_graph, event))
            violations.extend(self._check_object_status_conflict(temp_graph, event))
            violations.extend(self._check_location_conflict(temp_graph, event))
            violations.extend(
                self._check_unique_object_multiple_owners(temp_graph, event)
            )
            temp_graph.apply_event(event)

        return violations

    def _check_object_status_conflict(
        self,
        graph: StoryStateGraph,
        event: Event,
    ) -> list[Violation]:
        if event.object is None or event.action not in self.OBJECT_USE_ACTIONS:
            return []

        status = graph.get_state(event.object, "status")
        if status not in {"destroyed", "broken"}:
            return []

        return [
            Violation(
                type="object_status_conflict",
                message=(
                    f"{event.object} is {status} but is used for action "
                    f"{event.action}."
                ),
                evidence={
                    "event_id": event.event_id,
                    "object": event.object,
                    "status": status,
                    "action": event.action,
                },
                suggestion=(
                    "Repair or replace the object before using it, or rewrite "
                    "the action so the unusable object is not involved."
                ),
            )
        ]

    def _check_dead_character_action(
        self,
        graph: StoryStateGraph,
        event: Event,
    ) -> list[Violation]:
        if event.actor is None or event.action in self.NON_PHYSICAL_ACTIONS:
            return []

        alive = graph.get_state(event.actor, "alive")
        if alive is not False:
            return []

        return [
            Violation(
                type="dead_character_action",
                message=f"{event.actor} is dead but performs action {event.action}.",
                evidence={
                    "event_id": event.event_id,
                    "actor": event.actor,
                    "action": event.action,
                    "alive": alive,
                },
                suggestion=(
                    "Rewrite the scene so the dead character does not physically act, "
                    "or add a valid revival event before this action."
                ),
            )
        ]

    def _check_ownership_conflict(
        self,
        graph: StoryStateGraph,
        event: Event,
    ) -> list[Violation]:
        if (
            event.actor is None
            or event.object is None
            or event.action not in self.OWNERSHIP_ACTIONS
        ):
            return []

        owner = graph.get_state(event.object, "owner")
        if owner is None or owner == event.actor:
            return []

        return [
            Violation(
                type="ownership_conflict",
                message=(
                    f"{event.actor} performs {event.action} with {event.object}, "
                    f"but current owner is {owner}."
                ),
                evidence={
                    "event_id": event.event_id,
                    "actor": event.actor,
                    "action": event.action,
                    "object": event.object,
                    "current_owner": owner,
                },
                suggestion=(
                    "Rewrite the event so the actor has the object, or add a valid "
                    "transfer before this action."
                ),
            )
        ]

    def _check_location_conflict(
        self,
        graph: StoryStateGraph,
        event: Event,
    ) -> list[Violation]:
        if (
            event.actor is None
            or event.location is None
            or event.action not in self.PHYSICAL_ACTIONS
        ):
            return []

        actor_location = graph.get_state(event.actor, "location")
        if actor_location is None or actor_location == event.location:
            return []

        return [
            Violation(
                type="location_conflict",
                message=(
                    f"{event.actor} is at {actor_location} but performs "
                    f"{event.action} at {event.location}."
                ),
                evidence={
                    "event_id": event.event_id,
                    "actor": event.actor,
                    "action": event.action,
                    "actor_location": actor_location,
                    "event_location": event.location,
                },
                suggestion=(
                    "Move the actor to the event location first, or change the event "
                    "location to match the actor's current location."
                ),
            )
        ]

    def _check_unique_object_multiple_owners(
        self,
        graph: StoryStateGraph,
        event: Event,
    ) -> list[Violation]:
        violations: list[Violation] = []
        for delta in event.state_deltas:
            if delta.attribute != "owner" or delta.value is None:
                continue

            current_owner = graph.get_state(delta.entity, "owner")
            transfer_like = event.action in self.TRANSFER_ACTIONS
            actor_is_current_owner = event.actor is not None and event.actor == current_owner

            if (
                current_owner is not None
                and current_owner != delta.value
                and not (transfer_like and actor_is_current_owner)
            ):
                violations.append(
                    Violation(
                        type="multiple_ownership_conflict",
                        message=(
                            f"{delta.entity} is assigned to {delta.value}, but current "
                            f"owner is {current_owner} and no valid transfer is present."
                        ),
                        evidence={
                            "event_id": event.event_id,
                            "object": delta.entity,
                            "current_owner": current_owner,
                            "new_owner": delta.value,
                            "action": event.action,
                        },
                        suggestion=(
                            "Use a valid transfer event from the current owner, or keep "
                            "the object owner unchanged."
                        ),
                    )
                )

        return violations
