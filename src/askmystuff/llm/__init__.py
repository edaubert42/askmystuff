"""The one interface every model call goes through.

`complete()` answers with the backend chosen by `ASKMYSTUFF_LLM` (`claude_cli`, the default, or
`gemini`), unless the call names one: the judge runs on the backend that did not answer.
`embed()` always uses Gemini. Never call a provider SDK anywhere else.
"""

import os

from askmystuff.llm import claude_cli, gemini
from askmystuff.llm.completion import Completion, ContextOverflow, LLMError

__all__ = [
    "BACKENDS",
    "Completion",
    "ContextOverflow",
    "LLMError",
    "complete",
    "configured_backend",
    "embed",
]

BACKENDS = ("claude_cli", "gemini")


def configured_backend() -> str:
    """The backend `ASKMYSTUFF_LLM` names, `claude_cli` when it is not set."""
    backend = os.environ.get("ASKMYSTUFF_LLM") or "claude_cli"
    if backend not in BACKENDS:
        raise LLMError(f"unknown ASKMYSTUFF_LLM {backend!r}: use one of {', '.join(BACKENDS)}")
    return backend


def complete(
    system: str,
    prompt: str,
    model: str | None = None,
    backend: str | None = None,
    max_output_tokens: int | None = None,
) -> Completion:
    """Answer `prompt`. `max_output_tokens` caps the answer on `gemini`; `claude_cli` ignores it."""
    backend = backend or configured_backend()
    if backend == "claude_cli":
        return claude_cli.complete(system, prompt, model)
    if backend == "gemini":
        return gemini.complete(system, prompt, model, max_output_tokens)
    raise LLMError(f"unknown backend {backend!r}: use one of {', '.join(BACKENDS)}")


def embed(texts: list[str], task: str) -> list[list[float]]:
    """Embed texts (768 dimensions). `task` is "document" for pages, "query" for questions."""
    return gemini.embed(texts, task)
