"""One Langfuse trace per question: a root `ask` observation, one span per stage.

`trace()` opens the root and `span()` a stage inside it; both are no-ops unless
`LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, so nothing is traced and nothing fails
without them (`LANGFUSE_BASE_URL` picks a self-hosted server). `run(name)` marks every trace opened
inside it as part of a benchmark run: tags `eval` and the run's name.
"""

import contextvars
import os
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, Literal

from langfuse import Langfuse, propagate_attributes

__all__ = ["Span", "client", "run", "span", "trace", "use"]

_client: Langfuse | None = None
_resolved = False  # False until the environment has been read, or `use` has set a client
_run: contextvars.ContextVar[str | None] = contextvars.ContextVar("askmystuff_run", default=None)


class Span:
    """A stage being traced; `update` takes Langfuse's fields (output, model, usage_details...)."""

    def __init__(self, observation: Any | None) -> None:
        self._observation = observation

    def update(self, **fields: Any) -> None:
        if self._observation is not None:
            self._observation.update(**fields)


def client() -> Langfuse | None:
    """The Langfuse client, or None when the keys are not in the environment."""
    global _client, _resolved
    if not _resolved:
        keys = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
        _client = Langfuse() if all(os.environ.get(k) for k in keys) else None
        _resolved = True
    return _client


def use(langfuse: Langfuse | None) -> None:
    """Use this client; None goes back to reading the environment. For tests."""
    global _client, _resolved
    _client, _resolved = langfuse, langfuse is not None


@contextmanager
def run(name: str) -> Generator[None]:
    """Tag the traces opened inside with `eval` and the run's name."""
    token = _run.set(name)
    try:
        yield
    finally:
        _run.reset(token)


@contextmanager
def trace(*, device: str, mode: str, question: str) -> Generator[Span]:
    """The root of one question's trace; its stages are the `span()`s opened inside."""
    langfuse = client()
    if langfuse is None:
        yield Span(None)
        return
    name = _run.get()
    with (
        propagate_attributes(
            trace_name="ask",
            tags=["eval", name] if name else None,
            metadata={"device": device, "mode": mode},
        ),
        langfuse.start_as_current_observation(
            name="ask",
            input=question,
            metadata={"device": device, "mode": mode, "question": question},
        ) as root,
    ):
        yield Span(root)


@contextmanager
def span(
    name: str, *, as_type: Literal["span", "generation"] = "span", **fields: Any
) -> Generator[Span]:
    """One stage of the trace: `embed`, `search` or `model`."""
    langfuse = client()
    if langfuse is None:
        yield Span(None)
        return
    with langfuse.start_as_current_observation(name=name, as_type=as_type, **fields) as observation:
        yield Span(observation)
