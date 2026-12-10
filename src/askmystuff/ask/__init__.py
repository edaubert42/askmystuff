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

from askmystuff import llm, retrieval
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


def ask(
    device_slug: str, question: str, mode: Mode = "rag", max_output_tokens: int | None = None
) -> Answer:
    start = time.perf_counter()
    embed_s = search_s = 0.0  # `full` mode neither embeds nor searches
    if mode == "rag":
        vector = llm.embed([question], task="query")[0]
        embed_s = time.perf_counter() - start
        hits = retrieval.search(device_slug, question, vector, k=TOP_K)
        search_s = time.perf_counter() - start - embed_s
        excerpts = [Excerpt(h.page, h.section, h.text) for h in hits]
    elif mode == "full":
        excerpts = [Excerpt(c.page, c.section, c.text) for c in retrieval.manual(device_slug)]
    else:
        raise AskError(f"unknown mode {mode!r}: use one of {', '.join(MODES)}")
    if not excerpts:
        raise AskError(f"no chunk of device {device_slug!r}: unknown slug, or manual not ingested")

    model_start = time.perf_counter()
    completion = llm.complete(
        prompt.system_prompt(device_slug),
        prompt.user_prompt(device_slug, excerpts, question),
        max_output_tokens=max_output_tokens,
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
    )
