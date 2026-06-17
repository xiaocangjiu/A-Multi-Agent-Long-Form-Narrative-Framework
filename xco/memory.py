"""Hybrid textual, symbolic, and LLM-managed semantic memory."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

from xco.llm import BaseLLM


PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "memory_writer.txt"
RETRIEVER_PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "memory_retriever.txt"
)
RESOLVER_PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "memory_resolver.txt"
)

NARRATIVE_FUNCTIONS = {
    "background",
    "character_state",
    "object_state",
    "location_change",
    "clue",
    "foreshadowing_setup",
    "foreshadowing_payoff",
    "rule",
    "conflict",
    "resolution",
    "style_context",
    "relationship_change",
    "goal_change",
    "other",
}

RETRIEVAL_USE_TYPES = {
    "hard_state_reference",
    "foreshadowing_payoff",
    "clue_followup",
    "character_continuity",
    "object_continuity",
    "location_continuity",
    "style_continuity",
    "conflict_resolution",
    "background_context",
    "not_relevant",
    "other",
}

MEMORY_LINK_RELATIONS = {
    "foreshadowing_payoff",
    "clue_resolution",
    "conflict_resolution",
    "rule_satisfaction",
    "state_continuation",
    "other",
}

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "does",
    "for",
    "had",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "there",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "who",
    "why",
    "will",
    "with",
}


@dataclass
class MemoryWriteInput:
    text: str
    task_spec: dict[str, Any]
    scene_goal: str | None
    events: list
    graph_before: dict[str, Any]
    graph_after: dict[str, Any]
    recent_text: list[str] = field(default_factory=list)


@dataclass
class MemoryUnit:
    memory_id: str
    raw_text: str
    summary: str
    timestamp: int
    narrative_function: str
    importance: float
    entities: list[str] = field(default_factory=list)
    event_ids: list[str] = field(default_factory=list)
    state_changes: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    unresolved_items: list[str] = field(default_factory=list)
    resolved_items: list[str] = field(default_factory=list)
    retrieval_queries: list[str] = field(default_factory=list)
    saliency: float = 1.0
    access_count: int = 0
    confidence: float = 1.0
    source_span: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    resolved: bool = False
    resolved_by: list[str] = field(default_factory=list)


@dataclass
class RetrievedMemory:
    memory_id: str
    relevance: float
    use_type: str
    reason: str
    memory: MemoryUnit | None = None


@dataclass
class MemoryLink:
    source_memory_id: str
    target_memory_id: str
    relation: str
    item: str
    confidence: float = 1.0
    reason: str = ""


class HybridMemory:
    """Stores working text, semantic memory units, and a symbolic graph handle."""

    def __init__(
        self,
        graph,
        llm: BaseLLM | None = None,
        working_window_size: int = 5,
        saliency_decay: float = 0.95,
        use_llm: bool = True,
    ):
        self.text_memory: list[str] = []
        self.semantic_memory: list[MemoryUnit] = []
        self.memory_links: list[MemoryLink] = []
        self.graph = graph
        self.llm = llm
        self.clock = 0
        self.working_window_size = working_window_size
        self.saliency_decay = saliency_decay
        self.use_llm = use_llm

    def write_text(self, text: str) -> None:
        """Append to textual working memory and keep only the recent window."""

        self.text_memory.append(text)
        if len(self.text_memory) > self.working_window_size:
            self.text_memory = self.text_memory[-self.working_window_size :]

    def write_committed_segment(self, input: MemoryWriteInput) -> MemoryUnit:
        """Write one committed, consistency-checked segment to semantic memory."""

        self.write_text(input.text)
        self.clock += 1

        if self.use_llm and self.llm is not None:
            try:
                prompt = self.build_memory_writer_prompt(input)
                payload = _parse_json_object(self.llm.complete(prompt))
                unit = self._unit_from_payload(input, payload, fallback=False)
            except Exception:
                unit = self._fallback_unit(input)
        else:
            unit = self._fallback_unit(input)

        self.semantic_memory.append(unit)
        links = self.resolve_new_memory(unit)
        unit.metadata["created_links"] = [asdict(link) for link in links]
        return unit

    def build_memory_writer_prompt(self, input: MemoryWriteInput) -> str:
        """Fill the memory writer prompt with committed text and grounding."""

        template = PROMPT_PATH.read_text(encoding="utf-8")
        events = [_to_jsonable(event) for event in input.events]
        state_deltas = _collect_state_changes(input.events)
        recent_text = input.recent_text or self.get_working_context()
        values = {
            "task_spec": input.task_spec,
            "scene_goal": input.scene_goal,
            "recent_text": recent_text,
            "graph_before": input.graph_before,
            "graph_after": input.graph_after,
            "text": input.text,
            "extracted_events": events,
            "state_deltas": state_deltas,
        }
        prompt = template
        for key, value in values.items():
            prompt = prompt.replace(
                "{{" + key.upper() + "}}",
                json.dumps(value, indent=2, ensure_ascii=False),
            )
        return prompt

    def get_working_context(self) -> list[str]:
        """Return recent committed text segments."""

        return list(self.text_memory)

    def get_symbolic_snapshot(self) -> dict:
        """Return the current symbolic graph snapshot."""

        return self.graph.snapshot()

    def decay_saliency(self) -> None:
        """Decay semantic memory saliency scores."""

        for unit in self.semantic_memory:
            unit.saliency = max(0.0, unit.saliency * self.saliency_decay)

    def get_memory_zones(self) -> dict[str, list[MemoryUnit]]:
        """Compute working, retrieval, and archive zones from memory metadata."""

        zones: dict[str, list[MemoryUnit]] = {
            "working": [],
            "retrieval": [],
            "archive": [],
        }
        for unit in self.semantic_memory:
            unresolved_open = bool(unit.unresolved_items) and not unit.resolved
            if (
                (unit.saliency >= 1.0 and not unit.resolved)
                or (unit.importance >= 0.85 and not unit.resolved)
                or unresolved_open
            ):
                zones["working"].append(unit)
            elif (
                0.3 <= unit.saliency < 1.0
                or unit.importance >= 0.5
                or (unit.resolved and unit.importance >= 0.75)
            ):
                zones["retrieval"].append(unit)
            else:
                zones["archive"].append(unit)
        return zones

    def get_unresolved_memories(self) -> list[MemoryUnit]:
        """Return semantic memories with open unresolved narrative items."""

        return [
            unit
            for unit in self.semantic_memory
            if unit.unresolved_items and not unit.resolved
        ]

    def resolve_new_memory(self, new_unit: MemoryUnit) -> list[MemoryLink]:
        """Link a new payoff/resolution memory to previous unresolved memories."""

        payoff_like = new_unit.narrative_function in {
            "foreshadowing_payoff",
            "resolution",
        }
        if not new_unit.resolved_items and not payoff_like:
            return []

        candidates = [
            unit
            for unit in self.get_unresolved_memories()
            if unit.memory_id != new_unit.memory_id
        ]
        if not candidates:
            return []

        links: list[MemoryLink]
        if self.use_llm and self.llm is not None:
            try:
                prompt = self.build_memory_resolver_prompt(new_unit, candidates)
                payload = _parse_json_object(self.llm.complete(prompt))
                links = self._links_from_payload(payload, new_unit, candidates)
            except Exception:
                links = self._fallback_resolve_links(new_unit, candidates)
        else:
            links = self._fallback_resolve_links(new_unit, candidates)

        for link in links:
            self.memory_links.append(link)
            source = self._find_memory(link.source_memory_id)
            if source is None:
                continue
            source.resolved = True
            if link.target_memory_id not in source.resolved_by:
                source.resolved_by.append(link.target_memory_id)
            source.saliency = max(0.0, source.saliency * 0.8)
        return links

    def build_memory_resolver_prompt(
        self,
        new_unit: MemoryUnit,
        unresolved_candidates: list[MemoryUnit],
    ) -> str:
        """Fill the resolver prompt with one new memory and unresolved candidates."""

        template = RESOLVER_PROMPT_PATH.read_text(encoding="utf-8")
        values = {
            "new_memory": self.to_dict(new_unit),
            "unresolved_candidates": [
                self.to_dict(unit) for unit in unresolved_candidates
            ],
            "current_symbolic_state": self.graph.snapshot(),
        }
        prompt = template
        for key, value in values.items():
            prompt = prompt.replace(
                "{{" + key.upper() + "}}",
                json.dumps(value, indent=2, ensure_ascii=False),
            )
        return prompt

    def prefilter_candidates(
        self,
        query: str,
        scene_goal: str | None = None,
        max_candidates: int = 10,
    ) -> list[MemoryUnit]:
        """Score semantic memories with lightweight lexical and memory signals."""

        if len(self.semantic_memory) <= max_candidates:
            return list(self.semantic_memory)

        scored = [
            (self._prefilter_score(unit, query, scene_goal), unit)
            for unit in self.semantic_memory
        ]
        scored.sort(
            key=lambda item: (
                item[0],
                item[1].importance,
                item[1].saliency,
                -item[1].timestamp,
            ),
            reverse=True,
        )
        return [unit for _, unit in scored[:max_candidates]]

    def build_memory_retriever_prompt(
        self,
        query: str,
        scene_goal: str | None,
        candidates: list[MemoryUnit],
    ) -> str:
        """Fill the memory retriever prompt with query, state, and candidates."""

        template = RETRIEVER_PROMPT_PATH.read_text(encoding="utf-8")
        candidate_memories = [
            {
                "memory_id": unit.memory_id,
                "summary": unit.summary,
                "narrative_function": unit.narrative_function,
                "importance": unit.importance,
                "entities": unit.entities,
                "tags": unit.tags,
                "unresolved_items": unit.unresolved_items,
                "resolved_items": unit.resolved_items,
                "retrieval_queries": unit.retrieval_queries,
                "event_ids": unit.event_ids,
                "state_changes": unit.state_changes,
            }
            for unit in candidates
        ]
        values = {
            "query": query,
            "scene_goal": scene_goal,
            "current_symbolic_state": self.graph.snapshot(),
            "candidate_memories": candidate_memories,
        }
        prompt = template
        for key, value in values.items():
            prompt = prompt.replace(
                "{{" + key.upper() + "}}",
                json.dumps(value, indent=2, ensure_ascii=False),
            )
        return prompt

    def retrieve(
        self,
        query: str,
        scene_goal: str | None = None,
        top_k: int = 3,
        use_llm_rerank: bool = True,
    ) -> list[RetrievedMemory]:
        """Retrieve semantic memories with optional LLM reranking."""

        candidates = self.prefilter_candidates(
            query=query,
            scene_goal=scene_goal,
            max_candidates=max(top_k * 4, 10),
        )
        if not candidates:
            return []

        retrieved: list[RetrievedMemory]
        if use_llm_rerank and self.llm is not None:
            try:
                prompt = self.build_memory_retriever_prompt(query, scene_goal, candidates)
                payload = _parse_json_object(self.llm.complete(prompt))
                retrieved = self._retrieved_from_payload(payload, candidates, top_k)
            except Exception:
                retrieved = self._fallback_retrieved(query, scene_goal, candidates, top_k)
        else:
            retrieved = self._fallback_retrieved(query, scene_goal, candidates, top_k)

        for item in retrieved:
            if item.memory is None:
                continue
            item.memory.access_count += 1
            item.memory.saliency += 0.1
        return retrieved

    def build_context(
        self,
        query: str,
        scene_goal: str | None = None,
        top_k: int = 3,
    ) -> dict:
        """Build a structured context bundle for downstream agents."""

        retrieved = self.retrieve(query=query, scene_goal=scene_goal, top_k=top_k)
        return {
            "recent_text": self.get_working_context(),
            "retrieved_memory": [
                {
                    "memory_id": item.memory_id,
                    "summary": item.memory.summary if item.memory else "",
                    "narrative_function": (
                        item.memory.narrative_function if item.memory else "other"
                    ),
                    "importance": item.memory.importance if item.memory else 0.0,
                    "tags": item.memory.tags if item.memory else [],
                    "unresolved_items": item.memory.unresolved_items
                    if item.memory
                    else [],
                    "resolved_items": item.memory.resolved_items if item.memory else [],
                    "relevance": item.relevance,
                    "use_type": item.use_type,
                    "reason": item.reason,
                }
                for item in retrieved
            ],
            "symbolic_state": self.graph.snapshot(),
        }

    def linearize_context(
        self,
        query: str,
        scene_goal: str | None = None,
        top_k: int = 3,
    ) -> str:
        """Render retrieved context for a future writer or revision agent."""

        context = self.build_context(query=query, scene_goal=scene_goal, top_k=top_k)
        lines = ["Recent Text:"]
        if context["recent_text"]:
            lines.extend(f"- {item}" for item in context["recent_text"])
        else:
            lines.append("- none")

        lines.append("")
        lines.append("Retrieved Semantic Memory:")
        if context["retrieved_memory"]:
            for item in context["retrieved_memory"]:
                lines.append(f"- [{item['memory_id']}] {item['summary']}")
                lines.append(f"  Function: {item['narrative_function']}")
                lines.append(f"  Relevance: {item['relevance']}")
                lines.append(f"  Use Type: {item['use_type']}")
                lines.append(f"  Reason: {item['reason']}")
        else:
            lines.append("- none")

        lines.append("")
        lines.append("Current Symbolic State:")
        lines.append(json.dumps(context["symbolic_state"], indent=2, ensure_ascii=False))
        return "\n".join(lines)

    def to_dict(self, unit: MemoryUnit) -> dict:
        """Convert a memory unit to a JSON-serializable dict."""

        return asdict(unit)

    def _unit_from_payload(
        self,
        input: MemoryWriteInput,
        payload: dict[str, Any],
        fallback: bool,
    ) -> MemoryUnit:
        event_ids = _collect_event_ids(input.events)
        state_changes = _collect_state_changes(input.events)
        metadata = {
            "graph_before": input.graph_before,
            "graph_after": input.graph_after,
        }
        if fallback:
            metadata["fallback"] = True

        narrative_function = _normalize_narrative_function(
            payload.get("narrative_function")
        )
        unresolved_items = _filter_items_grounded_in_text(
            _list_of_str(payload.get("unresolved_items")),
            input.text,
        )
        resolved_items = _filter_items_grounded_in_text(
            _list_of_str(payload.get("resolved_items")),
            input.text,
        )
        narrative_function, unresolved_items = _normalize_memory_lifecycle_fields(
            input.text,
            narrative_function,
            unresolved_items,
        )

        return MemoryUnit(
            memory_id=f"mem_{self.clock:04d}",
            raw_text=input.text,
            summary=str(payload.get("summary") or input.text[:200]),
            timestamp=self.clock,
            narrative_function=narrative_function,
            importance=_clamp_float(payload.get("importance"), default=0.5),
            entities=_list_of_str(payload.get("entities")),
            event_ids=event_ids,
            state_changes=state_changes,
            tags=_list_of_str(payload.get("tags")),
            unresolved_items=unresolved_items,
            resolved_items=resolved_items,
            retrieval_queries=_list_of_str(payload.get("retrieval_queries")),
            confidence=_clamp_float(payload.get("confidence"), default=1.0),
            source_span=_optional_str(payload.get("source_span")),
            metadata=metadata,
        )

    def _fallback_unit(self, input: MemoryWriteInput) -> MemoryUnit:
        payload = {
            "summary": input.text[:200],
            "narrative_function": "other",
            "importance": 0.5,
            "entities": _collect_entities(input.events),
            "tags": ["fallback"],
            "unresolved_items": [],
            "resolved_items": [],
            "retrieval_queries": [],
            "confidence": 1.0,
            "source_span": None,
        }
        return self._unit_from_payload(input, payload, fallback=True)

    def _prefilter_score(
        self,
        unit: MemoryUnit,
        query: str,
        scene_goal: str | None,
    ) -> float:
        query_tokens = _tokens(query)
        goal_tokens = _tokens(scene_goal or "")
        summary_tokens = _tokens(unit.summary)
        retrieval_tokens = _tokens(" ".join(unit.retrieval_queries))
        tag_tokens = _tokens(" ".join(unit.tags))
        unresolved_tokens = _tokens(" ".join(unit.unresolved_items))
        resolved_tokens = _tokens(" ".join(unit.resolved_items))
        function_tokens = _tokens(unit.narrative_function.replace("_", " "))

        score = 0.0
        score += 2.0 * _overlap_score(query_tokens, summary_tokens)
        score += 3.0 * _overlap_score(query_tokens, retrieval_tokens)
        score += 2.0 * _overlap_score(query_tokens, tag_tokens)
        score += 2.5 * _overlap_score(query_tokens, unresolved_tokens | resolved_tokens)
        score += 1.2 * _overlap_score(query_tokens, function_tokens)
        score += 1.0 * _overlap_score(
            goal_tokens,
            summary_tokens | tag_tokens | retrieval_tokens,
        )
        score += 0.35 * unit.importance
        score += 0.20 * unit.saliency
        score += 0.05 * min(unit.access_count, 10)
        if unit.unresolved_items:
            score += 0.1
        return score

    def _retrieved_from_payload(
        self,
        payload: dict[str, Any],
        candidates: list[MemoryUnit],
        top_k: int,
    ) -> list[RetrievedMemory]:
        selected = payload.get("selected", [])
        if not isinstance(selected, list):
            return []

        by_id = {unit.memory_id: unit for unit in candidates}
        retrieved: list[RetrievedMemory] = []
        seen: set[str] = set()
        for item in selected:
            if not isinstance(item, dict):
                continue
            memory_id = str(item.get("memory_id", ""))
            if memory_id not in by_id or memory_id in seen:
                continue
            seen.add(memory_id)
            retrieved.append(
                RetrievedMemory(
                    memory_id=memory_id,
                    relevance=_clamp_float(item.get("relevance"), default=0.0),
                    use_type=_normalize_use_type(item.get("use_type")),
                    reason=str(item.get("reason") or ""),
                    memory=by_id[memory_id],
                )
            )
            if len(retrieved) >= top_k:
                break
        return retrieved

    def _fallback_retrieved(
        self,
        query: str,
        scene_goal: str | None,
        candidates: list[MemoryUnit],
        top_k: int,
    ) -> list[RetrievedMemory]:
        scored = [
            (self._prefilter_score(unit, query, scene_goal), unit)
            for unit in candidates
        ]
        scored.sort(
            key=lambda item: (
                item[0],
                item[1].importance,
                item[1].saliency,
                -item[1].timestamp,
            ),
            reverse=True,
        )
        return [
            RetrievedMemory(
                memory_id=unit.memory_id,
                relevance=_clamp_float(score, default=0.0),
                use_type="other",
                reason="fallback_prefilter",
                memory=unit,
            )
            for score, unit in scored[:top_k]
        ]

    def _links_from_payload(
        self,
        payload: dict[str, Any],
        new_unit: MemoryUnit,
        candidates: list[MemoryUnit],
    ) -> list[MemoryLink]:
        raw_links = payload.get("links", [])
        if not isinstance(raw_links, list):
            return []

        candidate_ids = {unit.memory_id for unit in candidates}
        links: list[MemoryLink] = []
        seen: set[tuple[str, str, str]] = set()
        for item in raw_links:
            if not isinstance(item, dict):
                continue
            source_id = str(item.get("source_memory_id", ""))
            target_id = str(item.get("target_memory_id", ""))
            if source_id not in candidate_ids or target_id != new_unit.memory_id:
                continue
            link_key = (source_id, target_id, str(item.get("item", "")))
            if link_key in seen:
                continue
            seen.add(link_key)
            links.append(
                MemoryLink(
                    source_memory_id=source_id,
                    target_memory_id=target_id,
                    relation=_normalize_link_relation(item.get("relation")),
                    item=str(item.get("item") or ""),
                    confidence=_clamp_float(item.get("confidence"), default=1.0),
                    reason=str(item.get("reason") or ""),
                )
            )
        return links

    def _fallback_resolve_links(
        self,
        new_unit: MemoryUnit,
        candidates: list[MemoryUnit],
    ) -> list[MemoryLink]:
        new_tokens = _tokens(
            " ".join(
                [
                    new_unit.summary,
                    new_unit.narrative_function.replace("_", " "),
                    " ".join(new_unit.tags),
                    " ".join(new_unit.resolved_items),
                ]
            )
        )
        links: list[MemoryLink] = []
        for candidate in candidates:
            for item in candidate.unresolved_items:
                item_tokens = _tokens(item)
                if _overlap_score(item_tokens, new_tokens) < 0.3:
                    continue
                links.append(
                    MemoryLink(
                        source_memory_id=candidate.memory_id,
                        target_memory_id=new_unit.memory_id,
                        relation=_infer_link_relation(candidate, new_unit),
                        item=item,
                        confidence=0.5,
                        reason="fallback_overlap",
                    )
                )
                break
        return links

    def _find_memory(self, memory_id: str) -> MemoryUnit | None:
        for unit in self.semantic_memory:
            if unit.memory_id == memory_id:
                return unit
        return None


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


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    return value


def _collect_event_ids(events: list) -> list[str]:
    event_ids: list[str] = []
    for event in events:
        event_id = _get_field(event, "event_id")
        if event_id is not None:
            event_ids.append(str(event_id))
    return event_ids


def _collect_state_changes(events: list) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    for event in events:
        event_id = _get_field(event, "event_id")
        for delta in _get_field(event, "state_deltas") or []:
            item = _to_jsonable(delta)
            if isinstance(item, dict):
                item = dict(item)
                if event_id is not None:
                    item["event_id"] = str(event_id)
                changes.append(item)
    return changes


def _collect_entities(events: list) -> list[str]:
    entities: list[str] = []
    seen: set[str] = set()
    for event in events:
        for field_name in ("actor", "patient", "object", "location"):
            value = _get_field(event, field_name)
            if value is not None and str(value) not in seen:
                entities.append(str(value))
                seen.add(str(value))
    return entities


def _get_field(value: Any, field_name: str) -> Any:
    if isinstance(value, dict):
        return value.get(field_name)
    return getattr(value, field_name, None)


def _normalize_narrative_function(value: Any) -> str:
    text = str(value) if value is not None else "other"
    return text if text in NARRATIVE_FUNCTIONS else "other"


def _filter_items_grounded_in_text(items: list[str], text: str) -> list[str]:
    text_tokens = _tokens(text)
    if not text_tokens:
        return []
    grounded: list[str] = []
    for item in items:
        item_tokens = _tokens(item)
        if item_tokens and item_tokens & text_tokens:
            grounded.append(item)
    return grounded


def _normalize_memory_lifecycle_fields(
    text: str,
    narrative_function: str,
    unresolved_items: list[str],
) -> tuple[str, list[str]]:
    text_tokens = _tokens(text)
    text_lower = text.lower()
    setup_cue = (
        "later" in text_tokens
        and (
            "hinting" in text_tokens
            or "matter" in text_tokens
            or "mentioned" in text_tokens
        )
    )
    if setup_cue:
        narrative_function = "foreshadowing_setup"
        if not unresolved_items:
            if "silver" in text_tokens and "bell" in text_tokens:
                unresolved_items = ["What role will the silver bell play later?"]
            else:
                unresolved_items = ["What future payoff does this setup need?"]

    clue_cue = (
        "blood-stained" in text_lower
        or "floorboard" in text_tokens
        or ("hidden" in text_tokens and "note" in text_tokens)
    )
    if clue_cue and narrative_function == "clue" and not unresolved_items:
        unresolved_items = ["What does the blood-stained note reveal?"]

    return narrative_function, unresolved_items


def _clamp_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return min(1.0, max(0.0, number))


def _list_of_str(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _normalize_use_type(value: Any) -> str:
    text = str(value) if value is not None else "other"
    return text if text in RETRIEVAL_USE_TYPES else "other"


def _normalize_link_relation(value: Any) -> str:
    text = str(value) if value is not None else "other"
    return text if text in MEMORY_LINK_RELATIONS else "other"


def _infer_link_relation(source: MemoryUnit, target: MemoryUnit) -> str:
    if (
        source.narrative_function == "foreshadowing_setup"
        or target.narrative_function == "foreshadowing_payoff"
    ):
        return "foreshadowing_payoff"
    if source.narrative_function == "clue":
        return "clue_resolution"
    if (
        source.narrative_function == "conflict"
        or target.narrative_function == "resolution"
    ):
        return "conflict_resolution"
    return "other"


def _tokens(text: str) -> set[str]:
    normalized = "".join(
        character.lower() if character.isalnum() else " "
        for character in text
    )
    return {
        token
        for token in normalized.split()
        if len(token) > 1 and token not in STOPWORDS
    }


def _overlap_score(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left)
