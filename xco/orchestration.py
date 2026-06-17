"""Task-aware role synthesis for minimal X-Co orchestration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from xco.prompting import format_prompt


ROLE_TYPES = {
    "writer",
    "extractor",
    "checker",
    "reviser",
    "critic",
    "style",
    "character",
    "logic",
    "clue",
    "memory",
    "orchestrator",
}


@dataclass
class TaskSpec:
    premise: str
    genre: str
    style: str
    target_length: int | None = None
    constraints: list[str] = field(default_factory=list)


@dataclass
class AgentRoleSpec:
    name: str
    role_type: str
    responsibility: str
    trigger_condition: str
    memory_access: list[str]
    prompt_name: str | None = None
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.role_type not in ROLE_TYPES:
            self.role_type = "orchestrator"


@dataclass
class AgentTeamSpec:
    task_spec: TaskSpec
    roles: list[AgentRoleSpec]
    topology: str
    rationale: str


class RoleSynthesizer:
    """Create deterministic or optional LLM-generated role team specs."""

    def __init__(self, llm=None, use_llm: bool = False):
        self.llm = llm
        self.use_llm = use_llm

    def synthesize(self, task_spec: TaskSpec) -> AgentTeamSpec:
        """Synthesize an agent team specification for a task."""

        if self.use_llm and self.llm is not None:
            try:
                return self._synthesize_with_llm(task_spec)
            except Exception:
                pass
        return self._synthesize_deterministic(task_spec)

    def _synthesize_deterministic(self, task_spec: TaskSpec) -> AgentTeamSpec:
        roles = _base_roles()
        reasons = [
            "The base pipeline always needs drafting, event extraction, consistency checking, revision, and memory roles."
        ]
        feature_text = _feature_text(task_spec)

        if _contains_any(feature_text, ["mystery", "detective", "clue", "logic", "evidence"]):
            roles.extend([_clue_tracker(), _logic_auditor()])
            reasons.append(
                "The task is a mystery or evidence-driven narrative, so ClueTracker and LogicAuditor are included."
            )

        if _contains_any(feature_text, ["fairy", "children"]):
            roles.extend([_fantasy_world_builder(), _tone_polisher()])
            reasons.append(
                "The task has fairy-tale or children-story requirements, so FantasyWorldBuilder and TonePolisher are included."
            )

        if _contains_any(feature_text, ["script", "screenplay"]):
            roles.extend([_dialogue_polisher(), _scene_formatter()])
            reasons.append(
                "The task is script-oriented, so DialoguePolisher and SceneFormatter are included."
            )

        if _contains_any(
            feature_text,
            ["character consistency", "relationship", "persona"],
        ):
            roles.append(_character_consistency_checker())
            reasons.append(
                "Character consistency, relationship, or persona constraints require CharacterConsistencyChecker."
            )

        if _contains_any(feature_text, ["style", "tone", "prose"]):
            roles.append(_style_polisher())
            reasons.append(
                "Style, tone, or prose constraints require StylePolisher."
            )

        unique_roles = _dedupe_roles(roles)
        return AgentTeamSpec(
            task_spec=task_spec,
            roles=unique_roles,
            topology="draft_check_revise_memory",
            rationale=" ".join(reasons),
        )

    def _synthesize_with_llm(self, task_spec: TaskSpec) -> AgentTeamSpec:
        prompt = format_prompt("role_synthesizer", task_spec=asdict(task_spec))
        payload = _parse_json_object(self.llm.complete(prompt))
        roles = [
            AgentRoleSpec(
                name=str(item["name"]),
                role_type=str(item.get("role_type", "orchestrator")),
                responsibility=str(item.get("responsibility", "")),
                trigger_condition=str(item.get("trigger_condition", "")),
                memory_access=_list_of_str(item.get("memory_access")),
                prompt_name=_optional_str(item.get("prompt_name")),
                enabled=bool(item.get("enabled", True)),
            )
            for item in payload.get("roles", [])
            if isinstance(item, dict) and "name" in item
        ]
        if not roles:
            raise ValueError("RoleSynthesizer LLM output did not include roles")
        return AgentTeamSpec(
            task_spec=task_spec,
            roles=_dedupe_roles(roles),
            topology=str(payload.get("topology") or "draft_check_revise_memory"),
            rationale=str(payload.get("rationale") or ""),
        )


def _base_roles() -> list[AgentRoleSpec]:
    return [
        AgentRoleSpec(
            name="LeadWriter",
            role_type="writer",
            responsibility="Draft candidate story segments that satisfy the scene goal.",
            trigger_condition="Every scene drafting step.",
            memory_access=["textual", "semantic", "symbolic"],
            prompt_name="lead_writer",
        ),
        AgentRoleSpec(
            name="Archivist/EventExtractor",
            role_type="extractor",
            responsibility="Extract structured events and state deltas from candidate text.",
            trigger_condition="After each candidate or revised segment is produced.",
            memory_access=["symbolic"],
            prompt_name="archivist_event_extractor",
        ),
        AgentRoleSpec(
            name="ConsistencyChecker",
            role_type="checker",
            responsibility="Check extracted events against hard symbolic state.",
            trigger_condition="Before any segment is committed.",
            memory_access=["symbolic"],
        ),
        AgentRoleSpec(
            name="RevisionAgent",
            role_type="reviser",
            responsibility="Revise candidate text to fix consistency violations.",
            trigger_condition="When ConsistencyChecker reports violations.",
            memory_access=["textual", "semantic", "symbolic"],
            prompt_name="revision_agent",
        ),
        AgentRoleSpec(
            name="MemoryWriter/Retriever",
            role_type="memory",
            responsibility="Write grounded semantic memory and retrieve relevant memories for continuity.",
            trigger_condition="After commit and before future drafting.",
            memory_access=["textual", "semantic", "symbolic"],
            prompt_name="memory_writer",
        ),
    ]


def _clue_tracker() -> AgentRoleSpec:
    return AgentRoleSpec(
        name="ClueTracker",
        role_type="clue",
        responsibility="Track clues, unresolved evidence, and payoff obligations.",
        trigger_condition="When the task involves clues, evidence, or mystery setup.",
        memory_access=["semantic", "symbolic"],
    )


def _logic_auditor() -> AgentRoleSpec:
    return AgentRoleSpec(
        name="LogicAuditor",
        role_type="logic",
        responsibility="Audit deductions and causal logic across scenes.",
        trigger_condition="When logical deduction or evidence consistency matters.",
        memory_access=["semantic", "symbolic"],
    )


def _fantasy_world_builder() -> AgentRoleSpec:
    return AgentRoleSpec(
        name="FantasyWorldBuilder",
        role_type="critic",
        responsibility="Maintain fairy-tale world rules, motifs, and magical framing.",
        trigger_condition="When the genre is fairy tale or children fantasy.",
        memory_access=["semantic", "symbolic"],
    )


def _tone_polisher() -> AgentRoleSpec:
    return AgentRoleSpec(
        name="TonePolisher",
        role_type="style",
        responsibility="Keep tone accessible, whimsical, and age-appropriate.",
        trigger_condition="When the task targets children or a fairy-tale tone.",
        memory_access=["textual", "semantic"],
    )


def _dialogue_polisher() -> AgentRoleSpec:
    return AgentRoleSpec(
        name="DialoguePolisher",
        role_type="style",
        responsibility="Polish dialogue for voice, pacing, and subtext.",
        trigger_condition="When the output format depends on dialogue.",
        memory_access=["textual", "semantic"],
    )


def _scene_formatter() -> AgentRoleSpec:
    return AgentRoleSpec(
        name="SceneFormatter",
        role_type="style",
        responsibility="Format scenes for screenplay or script conventions.",
        trigger_condition="When the genre is script or screenplay.",
        memory_access=["textual"],
    )


def _character_consistency_checker() -> AgentRoleSpec:
    return AgentRoleSpec(
        name="CharacterConsistencyChecker",
        role_type="character",
        responsibility="Check persona, relationship, and character-state continuity.",
        trigger_condition="When character consistency or relationship constraints are present.",
        memory_access=["semantic", "symbolic"],
    )


def _style_polisher() -> AgentRoleSpec:
    return AgentRoleSpec(
        name="StylePolisher",
        role_type="style",
        responsibility="Polish prose style, tone, and surface consistency.",
        trigger_condition="When style, tone, or prose constraints are present.",
        memory_access=["textual", "semantic"],
    )


def _feature_text(task_spec: TaskSpec) -> str:
    return " ".join(
        [
            task_spec.premise,
            task_spec.genre,
            task_spec.style,
            " ".join(task_spec.constraints),
        ]
    ).lower()


def _contains_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _dedupe_roles(roles: list[AgentRoleSpec]) -> list[AgentRoleSpec]:
    seen: set[str] = set()
    result: list[AgentRoleSpec] = []
    for role in roles:
        if role.name in seen:
            continue
        seen.add(role.name)
        result.append(role)
    return result


def _parse_json_object(raw_output: str) -> dict[str, Any]:
    stripped = raw_output.strip()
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


def _list_of_str(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)
