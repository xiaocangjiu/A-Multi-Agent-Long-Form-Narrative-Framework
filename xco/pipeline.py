"""Minimal X-Co pipeline connecting writer, checker, graph, and memory."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from xco.memory import MemoryWriteInput
from xco.schemas import Event


@dataclass
class PipelineStepResult:
    scene_goal: str
    candidate_text: str
    revised_text: str | None
    final_text: str
    events: list
    violations_before_revision: list
    violations_after_revision: list
    committed: bool
    memory_id: str | None


class MinimalXCoPipeline:
    """A minimal single-step X-Co orchestration pipeline."""

    def __init__(
        self,
        llm,
        graph,
        memory,
        event_extractor,
        checker,
        lead_writer,
        revision_agent,
        max_revision_rounds: int = 1,
    ):
        self.llm = llm
        self.graph = graph
        self.memory = memory
        self.event_extractor = event_extractor
        self.checker = checker
        self.lead_writer = lead_writer
        self.revision_agent = revision_agent
        self.max_revision_rounds = max_revision_rounds
        self.segment_clock = 0

    def run_scene(self, scene_goal: str, task_spec: dict) -> PipelineStepResult:
        """Run one scene through generation, checking, optional revision, and commit."""

        context = self.memory.build_context(query=scene_goal, scene_goal=scene_goal)
        candidate_text = self.lead_writer.generate(scene_goal, context, task_spec)

        self.segment_clock += 1
        segment_id = f"seg_{self.segment_clock:04d}"
        events = assign_global_event_ids(
            self.event_extractor.extract(candidate_text, self.graph, task_spec),
            segment_id,
        )
        violations_before = self.checker.check(self.graph, events)
        final_text = candidate_text
        revised_text: str | None = None
        violations_after = list(violations_before)

        rounds = 0
        while violations_after and rounds < self.max_revision_rounds:
            revised_text = self.revision_agent.revise(
                candidate_text=final_text,
                violations=violations_after,
                context=context,
                task_spec=task_spec,
                scene_goal=scene_goal,
            )
            final_text = revised_text
            events = assign_global_event_ids(
                self.event_extractor.extract(final_text, self.graph, task_spec),
                segment_id,
            )
            violations_after = self.checker.check(self.graph, events)
            rounds += 1

        if violations_after:
            return PipelineStepResult(
                scene_goal=scene_goal,
                candidate_text=candidate_text,
                revised_text=revised_text,
                final_text=final_text,
                events=events,
                violations_before_revision=violations_before,
                violations_after_revision=violations_after,
                committed=False,
                memory_id=None,
            )

        graph_before = self.graph.snapshot()
        for event in events:
            self.graph.apply_event(event)
        graph_after = self.graph.snapshot()
        memory_unit = self.memory.write_committed_segment(
            MemoryWriteInput(
                text=final_text,
                task_spec=task_spec,
                scene_goal=scene_goal,
                events=events,
                graph_before=graph_before,
                graph_after=graph_after,
                recent_text=self.memory.get_working_context(),
            )
        )

        return PipelineStepResult(
            scene_goal=scene_goal,
            candidate_text=candidate_text,
            revised_text=revised_text,
            final_text=final_text,
            events=events,
            violations_before_revision=violations_before,
            violations_after_revision=violations_after,
            committed=True,
            memory_id=memory_unit.memory_id,
        )


def assign_global_event_ids(events: list[Event], segment_id: str) -> list[Event]:
    """Return event copies with segment-scoped global event ids."""

    global_events: list[Event] = []
    for index, event in enumerate(events, start=1):
        local_event_id = event.event_id or f"e_{index:03d}"
        global_events.append(replace(event, event_id=f"{segment_id}_{local_event_id}"))
    return global_events


def pipeline_result_to_dict(result: PipelineStepResult) -> dict:
    """Convert a pipeline result to JSON-serializable data."""

    data = asdict(result)
    data["events"] = [asdict(event) for event in result.events]
    data["violations_before_revision"] = [
        asdict(violation) for violation in result.violations_before_revision
    ]
    data["violations_after_revision"] = [
        asdict(violation) for violation in result.violations_after_revision
    ]
    return data
