"""One Langfuse trace per question, against a real Postgres with pgvector.

The real Langfuse client runs with an in-memory exporter in place of its HTTP one (the network is
the only thing faked), so a test reads the spans the client would have sent. Model calls are faked
as in `test_ask.py`.
"""

import json
import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_ask import QUESTION, FakeModel, add_manual  # pyright: ignore[reportUnknownVariableType]

from askmystuff import llm, tracing
from askmystuff.ask import ask

ROOT = Path(__file__).parent.parent


class Exported:
    """The spans Langfuse would have sent, read back."""

    def __init__(self, client: Langfuse, exporter: InMemorySpanExporter) -> None:
        self.client, self.exporter = client, exporter

    @property
    def spans(self) -> list[ReadableSpan]:
        self.client.flush()
        return list(self.exporter.get_finished_spans())

    def by_name(self) -> dict[str, ReadableSpan]:
        return {s.name: s for s in self.spans}


def field(span: ReadableSpan, name: str) -> Any:
    """A JSON attribute of an observation, e.g. `output`, `metadata.question`."""
    raw = str((span.attributes or {})[f"langfuse.observation.{name}"])
    try:  # Langfuse sends strings as they are and everything else as JSON
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def ids(span: ReadableSpan) -> tuple[int, int]:
    """The (trace id, span id) of a span."""
    context = span.get_span_context()
    assert context is not None
    return context.trace_id, context.span_id


@pytest.fixture
def exported(monkeypatch: pytest.MonkeyPatch) -> Iterator[Exported]:
    exporter = InMemorySpanExporter()
    # Langfuse keeps one tracer per public key, so each test needs its own key to get its exporter.
    client = Langfuse(
        public_key=f"pk-test-{uuid.uuid4().hex}",
        secret_key="sk-test",
        base_url="http://localhost:1",
        span_exporter=exporter,
    )
    tracing.use(client)
    yield Exported(client, exporter)
    tracing.use(None)
    client.shutdown()


@pytest.fixture
def fake(migrated: str, monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    monkeypatch.setenv("DATABASE_URL", migrated)
    with psycopg.connect(migrated, autocommit=True) as conn:
        add_manual(conn, "printer", {p: f"Page {p} imprimante" for p in (3, 1, 8, 2, 7, 4, 6, 5)})
    model = FakeModel()
    monkeypatch.setattr(llm, "complete", model.complete)
    monkeypatch.setattr(llm, "embed", model.embed)
    return model


# --- criterion 1: one trace, three spans, the metadata ---------------------------------------


def test_one_question_is_one_trace_with_embed_search_and_model_spans(
    fake: FakeModel, exported: Exported
) -> None:
    ask("printer", QUESTION)

    spans = exported.by_name()
    assert sorted(spans) == ["ask", "embed", "model", "search"]
    assert len({ids(s)[0] for s in spans.values()}) == 1
    root = spans["ask"]
    assert root.parent is None
    for name in ("embed", "search", "model"):
        parent = spans[name].parent
        assert parent is not None and parent.span_id == ids(root)[1]


def test_the_trace_carries_the_device_the_mode_and_the_question(
    fake: FakeModel, exported: Exported
) -> None:
    ask("printer", QUESTION)

    root = exported.by_name()["ask"]
    assert field(root, "metadata.device") == "printer"
    assert field(root, "metadata.mode") == "rag"
    assert field(root, "metadata.question") == QUESTION


def test_the_search_span_holds_the_pages_scores_and_ranks(
    fake: FakeModel, exported: Exported
) -> None:
    ask("printer", QUESTION)

    hits = field(exported.by_name()["search"], "output")
    assert [h["page"] for h in hits] == [1, 2, 3, 4, 5]
    assert [h["vector_rank"] for h in hits] == [1, 2, 3, 4, 5]
    assert all(h["score"] > 0 for h in hits)
    assert hits[0]["score"] > hits[-1]["score"]
    assert {"text_rank"} <= hits[0].keys()


def test_the_model_span_holds_the_prompt_the_answer_the_tokens_and_the_cost(
    fake: FakeModel, exported: Exported
) -> None:
    ask("printer", QUESTION)

    model = exported.by_name()["model"]
    assert (model.attributes or {})["langfuse.observation.type"] == "generation"
    assert field(model, "model.name") == "fake-model"
    system, user = fake.prompts[0]
    assert field(model, "input") == [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    assert field(model, "output") == fake.reply
    assert field(model, "usage_details") == {"input": 1200, "output": 80}
    assert field(model, "cost_details") == {"total": 0.0042}


def test_the_embed_span_holds_the_question(fake: FakeModel, exported: Exported) -> None:
    ask("printer", QUESTION)

    assert field(exported.by_name()["embed"], "input") == QUESTION


def test_the_full_mode_has_a_model_span_and_no_embed_or_search(
    fake: FakeModel, exported: Exported
) -> None:
    ask("printer", QUESTION, mode="full")

    spans = exported.by_name()
    assert sorted(spans) == ["ask", "model"]
    assert field(spans["ask"], "metadata.mode") == "full"


# --- criterion 2: benchmark runs ---------------------------------------------------------------


def trace_tags(span: ReadableSpan) -> list[str]:
    tags = (span.attributes or {}).get("langfuse.trace.tags", ())
    return [str(tag) for tag in tags] if isinstance(tags, tuple) else []


def test_a_benchmark_run_tags_every_span_eval_and_the_run_name(
    fake: FakeModel, exported: Exported
) -> None:
    with tracing.run("reference-2026-12"):
        ask("printer", QUESTION)

    assert len(exported.spans) == 4
    assert all(trace_tags(s) == ["eval", "reference-2026-12"] for s in exported.spans)


def test_outside_a_run_the_trace_has_no_tag(fake: FakeModel, exported: Exported) -> None:
    ask("printer", QUESTION)

    assert all(trace_tags(s) == [] for s in exported.spans)


# --- criterion 3: no keys, no trace, no failure --------------------------------------------------


def test_without_langfuse_keys_nothing_is_traced_and_nothing_fails(
    fake: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(key, raising=False)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a Langfuse client was created without keys")

    monkeypatch.setattr(tracing, "Langfuse", refuse)
    tracing.use(None)

    with tracing.run("a-run"):
        answer = ask("printer", QUESTION)

    assert answer.text == fake.reply


def test_with_keys_set_the_client_is_created_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    sentinel = object()
    monkeypatch.setattr(tracing, "Langfuse", lambda: sentinel)
    tracing.use(None)

    assert tracing.client() is sentinel
    tracing.use(None)


def test_the_env_example_lists_the_langfuse_keys() -> None:
    names = re.findall(r"^#?\s*([A-Z_]+)=", (ROOT / ".env.example").read_text(), re.MULTILINE)
    assert {"LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"} <= set(names)
