# X-Co Core Release

This repository contains the core implementation of X-Co, a system-level framework for long-form narrative generation with task-aware multi-agent orchestration, event-centric state tracking, tri-layer memory, and draft--check--revise control.


## Core Workflow

X-Co follows a compact generation-time control loop:

1. Task-aware role orchestration selects and parameterizes reusable roles.
2. The Lead Writer drafts a candidate narrative unit.
3. The Archivist extracts structured Events and StateDeltas.
4. The Story State Graph applies proposed graph updates.
5. The Consistency Checker validates graph-derived constraints.
6. The tri-layer memory updates textual, semantic, and symbolic memory after accepted units.
7. The Revision Agent performs constrained revision when violations are detected.

## Directory Structure

```text
xco_core_release/
  README.md
  requirements.txt
  xco/
    __init__.py
    agents.py
    checker.py
    event_extractor.py
    llm.py
    memory.py
    orchestration.py
    pipeline.py
    prompting.py
    schemas.py
    state_graph.py
  prompts/
    archivist_event_extractor.txt
    lead_writer.txt
    memory_resolver.txt
    memory_retriever.txt
    memory_writer.txt
    outline_planner.txt
    revision_agent.txt
    role_synthesizer.txt
```

## Core Modules

- `xco.orchestration`: task-aware role synthesis and base role configuration.
- `xco.agents`: Lead Writer and Revision Agent wrappers.
- `xco.event_extractor`: Archivist-style structured event extraction.
- `xco.state_graph`: Story State Graph construction and update.
- `xco.checker`: graph-derived consistency checking.
- `xco.memory`: tri-layer textual, semantic, and symbolic memory utilities.
- `xco.pipeline`: minimal draft--extract--check--revise pipeline.
- `xco.prompting`: prompt template loading and formatting.
- `xco.llm`: minimal OpenAI-compatible local vLLM client.
- `xco.schemas`: shared Event, StateDelta, and Violation dataclasses.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Local LLM / vLLM Endpoint

The included `VLLMClient` expects an OpenAI-compatible chat-completions endpoint. A typical local endpoint is:

```text
http://127.0.0.1:18001/v1/chat/completions
```

Example client setup:

```python
from xco import VLLMClient

llm = VLLMClient(
    base_url="http://127.0.0.1:18001",
    model="your-local-model",
    api_key="EMPTY",
)
```

Do not place private API keys, tokens, or private service addresses in this repository.

## Minimal Import Example

```python
from xco import (
    ConsistencyChecker,
    EventExtractor,
    HybridMemory,
    LeadWriter,
    MinimalXCoPipeline,
    RevisionAgent,
    StoryStateGraph,
    TaskSpec,
    VLLMClient,
)

llm = VLLMClient(base_url="http://127.0.0.1:18001", model="your-local-model")
graph = StoryStateGraph()
memory = HybridMemory(graph, llm=llm, use_llm=False)

pipeline = MinimalXCoPipeline(
    llm=llm,
    graph=graph,
    memory=memory,
    event_extractor=EventExtractor(llm),
    checker=ConsistencyChecker(),
    lead_writer=LeadWriter(llm),
    revision_agent=RevisionAgent(llm),
)

task = TaskSpec(
    premise="A mystery story about a missing key.",
    genre="mystery",
    style="concise prose",
    constraints=["Track object ownership and character location consistently."],
)

result = pipeline.run_scene(
    scene_goal="Introduce the locked study and the missing key.",
    task_spec=task.__dict__,
)
print(result.final_text)
```

