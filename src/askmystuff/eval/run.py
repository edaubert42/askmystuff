"""The benchmark: `rag` against `full` on the reference questions.

Usage: uv run python -m askmystuff.eval.run [--mode rag] [--mode full] [--subset ci]
           [--resume EARLIER.jsonl] [--compare EARLIER.jsonl] [--comment F.md]
           [--questions F] [--subset-file F] [--out DIR]

Each question is asked in each mode (both by default), then judged: against the 5 chunks `rag`
retrieved, and in `full` against the pages the answer cites. Writes `DIR/<date>-<backend>.jsonl`,
a row per question and mode, and the table of `eval.report` next to it (`.md`), and prints it.
A manual too long for the model is a `context_overflow` row, any other failed model call an
`error` row; the run goes on. The `.jsonl` grows a row at a time: `--resume` keeps the rows of an
interrupted run, except its `error` ones, and asks only the rest (it does not check that the
questions, the manuals and the backend are the same). `--compare` prints each metric's difference
with an earlier `.jsonl` and exits 1 when recall@5 or correct refusals dropped; `--comment` writes
the comment CI posts on a pull request (`eval.report.comment`) and exits 1 when a question has an
`error` row: a rate over the questions left proves nothing. The CI baseline: `eval/README.md`.
Needs the ingested database and the keys of both backends of `llm.complete()`, one answers and the
other judges.
"""

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, cast

from askmystuff import llm
from askmystuff.ask import MODES, AskError, Mode, ask
from askmystuff.eval import report
from askmystuff.eval.check_questions import DEFAULT_QUESTIONS, Question, load
from askmystuff.eval.judge import judge
from askmystuff.eval.retrieval import DEFAULT_OUT, DEFAULT_SUBSET, K, recall_at_k, select

__all__ = ["main"]

Row = dict[str, Any]
# What a row holds besides the question: None when nothing was measured.
MEASURED = [
    *("error", "answer", "citations", "refused", "verdict", "retrieved_pages", "recall_hit"),
    *("timings", "input_tokens", "output_tokens", "cost_usd", "model"),
]
REQUIRED = {"id", "mode", "status", "type"}  # what a results file must have in each row


def row_of(question: Question, mode: Mode, status: str = "ok", **measured: Any) -> Row:
    identity = {"id": question.id, "device": question.device, "type": question.type, "mode": mode}
    return identity | {"status": status} | dict.fromkeys(MEASURED) | measured


def evaluate(question: Question, mode: Mode) -> Row:
    """Ask one question in one mode and judge the answer; a failed model call is a status."""
    try:
        answer = ask(question.device, question.question, mode)
    except llm.ContextOverflow as error:
        return row_of(question, mode, "context_overflow", error=str(error))
    except (llm.LLMError, AskError) as error:
        return row_of(question, mode, "error", error=str(error))
    pages = [e.page for e in answer.excerpts]
    cited = {page for _, page in answer.citations}
    # The whole manual is too long to judge against: `full` is judged on the pages it cites.
    excerpts = answer.excerpts if mode == "rag" else [e for e in answer.excerpts if e.page in cited]
    try:
        verdict = judge(
            question.question,
            question.expected_answer,
            answer.text,
            excerpts,
            question_type=question.type,
        )
    except llm.LLMError as error:
        return row_of(question, mode, "error", error=f"judge: {error}")
    hit = None  # only `rag` retrieves, and only a question with an expected page has a recall
    if mode == "rag" and question.expected_pages:
        hit = bool(recall_at_k(question.expected_pages, pages, K))
    completion = answer.completion
    return row_of(
        question,
        mode,
        answer=answer.text,
        citations=[list(c) for c in answer.citations],
        refused=answer.refused,
        verdict=dataclasses.asdict(verdict),
        retrieved_pages=pages if mode == "rag" else None,
        recall_hit=hit,
        timings=dataclasses.asdict(answer.timings),
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=completion.cost_usd,
        model=completion.model,
    )


def load_results(path: Path) -> list[Row]:
    """The rows of an earlier results file; ValueError when it is not one."""
    try:
        rows: list[object] = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
        ]
        if not all(isinstance(row, dict) and row.keys() >= REQUIRED for row in rows):
            raise ValueError(f"a row lacks one of {sorted(REQUIRED)}")
    except ValueError as error:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        raise ValueError(f"{path}: not a results file of askmystuff.eval.run ({error})") from error
    return cast(list[Row], rows)


def ask_all(questions: list[Question], modes: list[Mode], kept: list[Row], path: Path) -> list[Row]:
    """The rows of `kept` this run asks for, then one per question left, written as they come."""
    wanted = {(q.id, mode) for mode in modes for q in questions}
    rows = [r for r in kept if r["status"] != "error" and (r["id"], r["mode"]) in wanted]
    done = {(r["id"], r["mode"]) for r in rows}
    path.write_text("".join(map(_line, rows)), encoding="utf-8")
    for mode in modes:
        for question in questions:
            if (question.id, mode) in done:
                continue
            rows.append(evaluate(question, mode))
            with path.open("a", encoding="utf-8") as file:
                file.write(_line(rows[-1]))
            print(f"{mode} {question.id}: {rows[-1]['status']}", file=sys.stderr)
    return rows


def _line(row: Row) -> str:
    return json.dumps(row, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="rag against full on the reference questions.")
    parser.add_argument("--mode", action="append", choices=MODES, help="rag and full by default")
    parser.add_argument("--subset", choices=["ci"], help="only the questions of the CI subset")
    parser.add_argument("--resume", type=Path, help="an interrupted run's .jsonl to complete")
    parser.add_argument("--compare", type=Path, help="an earlier results .jsonl to compare with")
    parser.add_argument("--comment", type=Path, help="where to write a pull request's comment")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--subset-file", type=Path, default=DEFAULT_SUBSET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where the results go")
    args = parser.parse_args(argv)
    try:
        questions = load(args.questions)
        if args.subset:
            questions = select(questions, args.subset_file)
        earlier = load_results(args.compare) if args.compare else None
        kept = load_results(args.resume) if args.resume else []
        backend = llm.configured_backend()
    except (OSError, ValueError, llm.LLMError) as error:
        print(error, file=sys.stderr)
        return 2

    stem = args.out / f"{date.today().isoformat()}-{backend}"
    args.out.mkdir(parents=True, exist_ok=True)
    modes = list(dict.fromkeys(args.mode or MODES))
    rows = ask_all(questions, modes, kept, stem.with_suffix(".jsonl"))

    summary = report.summarize(rows)
    markdown = report.table(summary) + "\n" + report.NOISE + "\n"
    stem.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    before = report.summarize(earlier) if earlier is not None else None
    if args.comment:
        args.comment.write_text(report.comment(summary, before), encoding="utf-8")
    missing = report.unmeasured(summary) if args.comment else 0
    if missing:
        print(f"\nnot measured: {missing}, a model call failed", file=sys.stderr)
    if before is None:
        return 1 if missing else 0

    print(f"\ndifference with {args.compare}\n\n" + report.difference(summary, before), end="")
    if worse := report.dropped(summary, before):
        print(f"\ndropped: {', '.join(worse)}", file=sys.stderr)
    return 1 if worse or missing else 0


if __name__ == "__main__":
    sys.exit(main())
