"""The agent's trajectory: did it search the manual of the question's device, and only that one?

Usage: uv run python -m askmystuff.eval.trajectory [--subset ci] [--questions F] [--out D]

The agent (`run_agent`, no user) gets each reference question with its device named in front,
"Mon appareil : <brand> <model>. <question>", since it has no device picker. Each question is
scored on the agent's tool calls:

- right tool: a `search_manual` call on the expected device that did not fail;
- right device: no call names another device (in its `device` argument), failed calls included;
- steps: the number of tool calls.

A question that never searches is not the right tool, even when it is the right device. A question
whose run fails (model or database error) is recorded with its error, scores neither and has no
steps; the run goes on. The median counts the questions that ran. The results go to
`<out>/<YYYY-MM-DD>-trajectory.json` (`eval/results/` by default), and a table per device to stdout.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import psycopg

from askmystuff import llm
from askmystuff.agent import Step, run_agent
from askmystuff.db import DatabaseError
from askmystuff.eval.check_questions import DEFAULT_QUESTIONS, ROOT, Question, load
from askmystuff.fetch import DEFAULT_MANUALS, Manual, load_manuals
from askmystuff.llm import LLMError

__all__ = ["Score", "main", "score"]

SUBSETS = {"ci": ROOT / "eval" / "ci_subset.txt"}
DEFAULT_OUT = ROOT / "eval" / "results"


@dataclass(frozen=True)
class Score:
    right_tool: bool
    right_device: bool
    steps: int


def score(device: str, steps: list[Step]) -> Score:
    """The score of the agent's `steps` on a question about `device`."""
    right_tool = any(
        s.tool == "search_manual" and s.error is None and s.arguments.get("device") == device
        for s in steps
    )
    others = [s for s in steps if "device" in s.arguments and s.arguments["device"] != device]
    return Score(right_tool, not others, len(steps))


def asked(question: Question, manual: Manual) -> str:
    """The question as the agent gets it: its device named in front."""
    return f"Mon appareil : {manual.brand} {manual.model}. {question.question}"


def run(question: Question, manual: Manual) -> dict[str, Any]:
    """One question's run: what the agent was asked, its scores and its calls."""
    text = asked(question, manual)
    record: dict[str, Any] = {"id": question.id, "device": question.device, "type": question.type}
    record["asked"] = text
    try:
        answer = run_agent(text)
    except (DatabaseError, LLMError, psycopg.Error) as error:
        failed = {"right_tool": False, "right_device": False, "steps": None, "refused": None}
        return record | failed | {"calls": [], "error": str(error)}
    calls = [{"tool": s.tool, "arguments": s.arguments, "error": s.error} for s in answer.steps]
    scores = asdict(score(question.device, answer.steps))
    return record | scores | {"refused": answer.refused, "calls": calls, "error": None}


def summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    steps = [r["steps"] for r in runs if r["steps"] is not None]
    return {
        "questions": len(runs),
        "right_tool": sum(r["right_tool"] for r in runs),
        "right_device": sum(r["right_device"] for r in runs),
        "median_steps": statistics.median(steps) if steps else None,
        "errors": sum(r["error"] is not None for r in runs),
    }


def table(runs: list[dict[str, Any]]) -> str:
    """One row per device, in the order of the questions, then all of them."""
    devices = list(dict.fromkeys(r["device"] for r in runs))
    groups = [(d, [r for r in runs if r["device"] == d]) for d in devices] + [("all", runs)]
    width = max(len(name) for name, _ in groups)
    header = f"{'device':<{width}}  questions  right tool  right device  median steps"
    lines = [header]
    for name, group in groups:
        s, n = summary(group), len(group)
        median = "-" if s["median_steps"] is None else f"{s['median_steps']:g}"
        lines.append(
            f"{name:<{width}}  {n:>9}  {f'{s["right_tool"]}/{n}':>10}"
            f"  {f'{s["right_device"]}/{n}':>12}  {median:>12}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the agent's tool calls.")
    parser.add_argument("--subset", choices=sorted(SUBSETS), help="run only these question ids")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--manuals", type=Path, default=DEFAULT_MANUALS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        backend = llm.configured_backend()
        questions = load(args.questions)
        manuals = {m.slug: m for m in load_manuals(args.manuals)}
        if args.subset:
            ids = set(SUBSETS[args.subset].read_text().split())
            if missing := sorted(ids - {q.id for q in questions}):
                raise ValueError(f"subset id(s) not in {args.questions}: {', '.join(missing)}")
            questions = [q for q in questions if q.id in ids]
        if unknown := sorted({q.device for q in questions} - set(manuals)):
            raise ValueError(f"unknown device(s) {', '.join(unknown)}: not in {args.manuals}")
    except (OSError, ValueError, LLMError) as error:  # ManualsError is a ValueError
        print(error, file=sys.stderr)
        return 2
    runs = [run(q, manuals[q.device]) for q in questions]
    results = {
        "date": date.today().isoformat(),
        "backend": backend,
        "subset": args.subset or "all",
        "summary": summary(runs),
        "questions": runs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{results['date']}-trajectory.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(table(runs))
    print(f"\nwritten to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
