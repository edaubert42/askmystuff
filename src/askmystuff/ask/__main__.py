"""Usage: uv run python -m askmystuff.ask "question" --device SLUG [--mode rag|full]"""

import argparse
import logging
import sys
from collections.abc import Sequence

import psycopg

from askmystuff.ask import MODES, Answer, AskError, ask
from askmystuff.db import DatabaseError
from askmystuff.llm import LLMError


def render(answer: Answer) -> str:
    c, t = answer.completion, answer.timings
    cited = " ".join(f"[{slug} p.{page}]" for slug, page in answer.citations) or "none"
    return "\n".join(
        [
            "Not found in the manual." if answer.refused else answer.text,
            "",
            f"citations: {cited}",
            f"tokens: {c.input_tokens} in, {c.output_tokens} out ({c.model})",
            f"cost: ${c.cost_usd:.4f}",
            f"timings: embed {t.embed_s:.2f}s, search {t.search_s:.2f}s,"
            f" model {t.model_s:.2f}s, total {t.total_s:.2f}s",
        ]
    )


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m askmystuff.ask", description="Ask a device's manual a question."
    )
    parser.add_argument("question")
    parser.add_argument("--device", required=True, help="the device's slug (data/manuals.yaml)")
    parser.add_argument("--mode", choices=MODES, default="rag")
    args = parser.parse_args(argv)
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")  # dropped citations
    try:
        answer = ask(args.device, args.question, args.mode)
    except (AskError, DatabaseError, LLMError, psycopg.Error) as error:
        print(error, file=sys.stderr)
        return 1
    print(render(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
