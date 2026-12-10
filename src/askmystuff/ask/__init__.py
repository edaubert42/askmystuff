"""Answer a question from the selected device's manual, citing manual and page.

`rag` puts the 5 chunks of hybrid search in the prompt, `full` every chunk of the manual in page
order. Both use the prompt of `ask/prompt.py`. A citation of a page that was not in the excerpts
is dropped from `Answer.citations` and logged; the text is kept as the model wrote it.
The command line is `uv run python -m askmystuff.ask "question" --device SLUG [--mode full]`.
"""

import logging
import time
from dataclasses import dataclass
from typing import Literal

from askmystuff import llm, retrieval, tracing
from askmystuff.ask import prompt
from askmystuff.ask.prompt import Excerpt
from askmystuff.llm import Completion

__all__ = ["MODES", "Answer", "AskError", "Mode", "Timings", "ask"]

Mode = Literal["rag", "full"]
MODES: tuple[Mode, ...] = ("rag", "full")
TOP_K = 5

log = logging.getLogger(__name__)


class AskError(Exception):
    """The question cannot be asked: an unknown mode, or a device without chunks."""


@dataclass(frozen=True)
class Timings:
    """Seconds spent embedding the question, searching, in the model, and in total."""

    embed_s: float
    search_s: float
    model_s: float
    total_s: float


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[tuple[str, int]]  # (slug, page), in the order the text cites them
    refused: bool  # the model replied NOT_FOUND
    completion: Completion
    timings: Timings
    excerpts: list[Excerpt]  # what the prompt held: the 5 chunks of `rag`, the manual of `full`


def _hit_fields(hit: retrieval.Hit) -> dict[str, object]:
    return {
        "page": hit.page,
        "score": hit.score,
        "vector_rank": hit.vector_rank,
        "text_rank": hit.text_rank,
    }


def ask(
    device_slug: str, question: str, mode: Mode = "rag", max_output_tokens: int | None = None
) -> Answer:
    """Answer from the manual; one Langfuse trace per call when `tracing` is configured."""
    if mode not in MODES:
        raise AskError(f"unknown mode {mode!r}: use one of {', '.join(MODES)}")
    with tracing.trace(device=device_slug, mode=mode, question=question) as root:
        answer = _ask(device_slug, question, mode, max_output_tokens)
        root.update(output=answer.text)
    return answer


def _ask(device_slug: str, question: str, mode: Mode, max_output_tokens: int | None) -> Answer:
    start = time.perf_counter()
    embed_s = search_s = 0.0  # `full` mode neither embeds nor searches
    if mode == "rag":
        with tracing.span("embed", input=question) as embed_span:
            vector = llm.embed([question], task="query")[0]
            embed_span.update(output={"dimensions": len(vector)})
        embed_s = time.perf_counter() - start
        with tracing.span("search", input=question) as search_span:
            hits = retrieval.search(device_slug, question, vector, k=TOP_K)
            search_span.update(output=[_hit_fields(h) for h in hits])
        search_s = time.perf_counter() - start - embed_s
        excerpts = [Excerpt(h.page, h.section, h.text) for h in hits]
    else:
        excerpts = [Excerpt(c.page, c.section, c.text) for c in retrieval.manual(device_slug)]
    if not excerpts:
        raise AskError(f"no chunk of device {device_slug!r}: unknown slug, or manual not ingested")

    system = prompt.system_prompt(device_slug)
    user = prompt.user_prompt(device_slug, excerpts, question)
    model_start = time.perf_counter()
    with tracing.span(
        "model",
        as_type="generation",
        input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    ) as model_span:
        completion = llm.complete(system, user, max_output_tokens=max_output_tokens)
        model_span.update(
            output=completion.text,
            model=completion.model,
            usage_details={"input": completion.input_tokens, "output": completion.output_tokens},
            cost_details={"total": completion.cost_usd},
        )
    model_s = time.perf_counter() - model_start

    refused = prompt.is_refusal(completion.text)
    given = {(device_slug, e.page) for e in excerpts}
    cited = [] if refused else prompt.citations(completion.text)
    for slug, page in cited:
        if (slug, page) not in given:
            log.warning("dropped citation [%s p.%d]: not in the excerpts", slug, page)
    return Answer(
        text=completion.text,
        citations=[c for c in cited if c in given],
        refused=refused,
        completion=completion,
        timings=Timings(embed_s, search_s, model_s, time.perf_counter() - start),
        excerpts=excerpts,
    )
