"""The agent: the model calls `list_devices` and `search_manual` until it can answer.

A loop written by hand over `llm.complete()`, in the text protocol of `agent/prompt.py`, so both
backends work. After `MAX_TOOL_CALLS` calls the model gets one last turn without tools: it answers
with what it has, and a reply that still calls a tool counts as a refusal. A call the model got
wrong goes back to it as an error and counts as a call. Citations and refusals follow `ask`: a
cited page that no search returned is dropped from `AgentAnswer.citations` and logged.
The command line is `uv run python -m askmystuff.agent "question" [--user ID]`; with a user, the
agent remembers the devices that user owns across runs (`tools.py`).
"""

import json
import logging
from dataclasses import asdict, dataclass
from typing import Any

from askmystuff import llm
from askmystuff.agent import prompt, tools
from askmystuff.agent.tools import Device, Passage, ToolError

__all__ = ["MAX_TOOL_CALLS", "AgentAnswer", "Step", "run_agent"]

MAX_TOOL_CALLS = 6

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Step:
    tool: str  # empty when the reply was not a valid tool call
    arguments: dict[str, Any]
    result_chars: int  # the size of the result, or of the error, returned to the model
    error: str | None = None


@dataclass(frozen=True)
class AgentAnswer:
    text: str
    citations: list[tuple[str, int]]  # (slug, page), in the order the text cites them
    refused: bool  # the model replied NOT_FOUND, or still called a tool after the last call
    steps: list[Step]


def run_agent(question: str, user: str | None = None) -> AgentAnswer:
    """Answer the question from the manuals.

    With a `user`, the devices that user owns are in the system prompt, and the model may
    `remember_device` and `my_devices`; without one, it has no memory.
    """
    owned = None if user is None else [d.slug for d in tools.my_devices(user)]
    system = prompt.system(MAX_TOOL_CALLS, owned)
    turns: list[tuple[str, str]] = []
    steps: list[Step] = []
    given: set[tuple[str, int]] = set()  # the (slug, page) of every passage returned
    while True:
        calls_left = MAX_TOOL_CALLS - len(steps)
        reply = llm.complete(system, prompt.user_prompt(question, turns, calls_left)).text
        call = prompt.tool_call(reply)
        if call is None:
            return _answer(reply, given, steps)
        if not calls_left:
            return AgentAnswer(prompt.NOT_FOUND, [], True, steps)
        result: list[Device] | list[Passage] = []
        error = call.error
        if error is None:
            try:
                result = tools.call(call.tool, call.arguments, user)
            except ToolError as e:
                error = str(e)
        given |= {(r.device, r.page) for r in result if isinstance(r, Passage)}
        data = {"error": error} if error else [asdict(r) for r in result]
        output = json.dumps(data, ensure_ascii=False)
        turns.append((reply.strip(), output))
        steps.append(Step(call.tool, call.arguments, len(output), error))


def _answer(text: str, given: set[tuple[str, int]], steps: list[Step]) -> AgentAnswer:
    refused = prompt.is_refusal(text)
    cited = [] if refused else prompt.citations(text)
    for slug, page in cited:
        if (slug, page) not in given:
            log.warning("dropped citation [%s p.%d]: no search returned it", slug, page)
    return AgentAnswer(text, [c for c in cited if c in given], refused, steps)
