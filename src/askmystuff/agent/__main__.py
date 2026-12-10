"""Usage: uv run python -m askmystuff.agent "question" [--user ID]"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence

import psycopg

from askmystuff.agent import AgentAnswer, run_agent
from askmystuff.db import DatabaseError
from askmystuff.llm import LLMError


def render(answer: AgentAnswer) -> str:
    cited = " ".join(f"[{slug} p.{page}]" for slug, page in answer.citations) or "none"
    text = "Not found in the manuals." if answer.refused else answer.text
    lines = [text, "", f"citations: {cited}", f"steps: {len(answer.steps)}"]
    for n, step in enumerate(answer.steps, start=1):
        args = ", ".join(
            f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in step.arguments.items()
        )
        outcome = f"error: {step.error}" if step.error else f"{step.result_chars} chars"
        lines.append(f"  {n}. {step.tool or '?'}({args}) -> {outcome}")
    return "\n".join(lines)


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m askmystuff.agent", description="Ask the manuals of your devices."
    )
    parser.add_argument("question")
    parser.add_argument("--user", help="who is asking: the agent remembers the devices they own")
    args = parser.parse_args(argv)
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")  # dropped citations
    try:
        answer = run_agent(args.question, args.user)
    except (DatabaseError, LLMError, psycopg.Error) as error:
        print(error, file=sys.stderr)
        return 1
    print(render(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
