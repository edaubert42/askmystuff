"""Check the reference questions: each quote is on its page, as the ingestion reads that page.

Usage: uv run python -m askmystuff.eval.check_questions [--questions F] [--manuals F] [--pdf-dir D]

`eval/questions.jsonl` holds one question per line: `{id, device, question, type,
expected_pages, quotes: [{page, text}], expected_answer}`. A question fails when its device is
not in `data/manuals.yaml`, when its type does not match its pages, or when a quote (case and
whitespace ignored) is not in the text the ingestion keeps for its page (`ingest.chunks_of`: a
page it drops, English or empty, holds no quote). The type matches its pages when:

- `single`: one expected page; `two_page`: two different pages; each expected page has a quote
  and each quote is on an expected page;
- `no_answer` and `trap`: no page and no quote, and the expected answer is a refusal, starting
  with "Non trouvé dans le manuel".

Every failing question is listed on stderr; the exit code is then 1 (2 when a file is unreadable).
Needs the manuals in `--pdf-dir` (`uv run python -m askmystuff.fetch`).
"""

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from askmystuff.eval.judge import QUESTION_TYPES, UNANSWERABLE
from askmystuff.fetch import DEFAULT_MANUALS, DEFAULT_OUT, load_manuals
from askmystuff.ingest.pages import chunks_of

ROOT = Path(__file__).parents[3]
DEFAULT_QUESTIONS = ROOT / "eval" / "questions.jsonl"
REFUSAL = "Non trouvé dans le manuel"
SPACES = re.compile(r"\s+")


@dataclass(frozen=True)
class Quote:
    page: int
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    device: str
    question: str
    type: str
    expected_pages: list[int]
    quotes: list[Quote]
    expected_answer: str


def load(path: Path) -> list[Question]:
    """The questions of a JSON Lines file; ValueError names the first malformed line."""
    questions: list[Question] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = cast(dict[str, Any], json.loads(line))
            quotes = [Quote(int(q["page"]), str(q["text"])) for q in raw["quotes"]]
            pages = [int(p) for p in raw["expected_pages"]]
            fields = ("id", "device", "question", "type", "expected_answer")
            text = {field: str(raw[field]) for field in fields}
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path}:{number}: not a question ({error!r})") from error
        questions.append(Question(**text, expected_pages=pages, quotes=quotes))
    return questions


def shape_problems(question: Question, devices: set[str]) -> list[str]:
    """What is wrong with a question without reading its manual: device, type, pages, quotes."""
    q = question
    problems: list[str] = []
    if q.device not in devices:
        problems.append(f"unknown device {q.device!r}")
    if q.type not in QUESTION_TYPES:
        return [*problems, f"unknown type {q.type!r}: use one of {', '.join(QUESTION_TYPES)}"]
    if q.type in UNANSWERABLE:
        if q.expected_pages or q.quotes:
            problems.append(f"a {q.type} question has no expected page and no quote")
        if not q.expected_answer.startswith(REFUSAL):
            problems.append(f"a {q.type} question expects a refusal: {REFUSAL!r}")
        return problems
    wanted = 1 if q.type == "single" else 2
    if len(set(q.expected_pages)) != len(q.expected_pages) or len(q.expected_pages) != wanted:
        problems.append(f"a {q.type} question has {wanted} different expected page(s)")
    quoted = {quote.page for quote in q.quotes}
    if missing := sorted(set(q.expected_pages) - quoted):
        problems.append(f"no quote for expected page(s) {missing}")
    if stray := sorted(quoted - set(q.expected_pages)):
        problems.append(f"quote on page(s) {stray}, not an expected page")
    return problems


def normalized(text: str) -> str:
    return SPACES.sub("", text).casefold()


def page_texts(pdf: Path) -> dict[int, str]:
    """The normalized text the ingestion keeps for each page (its parts joined)."""
    pages: dict[int, str] = {}
    for chunk in chunks_of(pdf):
        pages[chunk.page] = pages.get(chunk.page, "") + normalized(chunk.text)
    return pages


def quote_problems(question: Question, pages: dict[int, str]) -> list[str]:
    return [
        f"quote not on page {quote.page}: {quote.text!r}"
        for quote in question.quotes
        if normalized(quote.text) not in pages.get(quote.page, "")
    ]


def check(questions: list[Question], devices: set[str], pdf_dir: Path) -> dict[str, list[str]]:
    """The problems of each failing question, by id; each manual is read once."""
    failing: dict[str, list[str]] = {}
    manuals: dict[str, dict[int, str] | None] = {}
    seen: set[str] = set()
    for q in questions:
        problems = shape_problems(q, devices)
        if q.id in seen:
            problems.append("id used twice")
        seen.add(q.id)
        if q.quotes and q.device in devices:
            if q.device not in manuals:
                pdf = pdf_dir / f"{q.device}.pdf"
                manuals[q.device] = page_texts(pdf) if pdf.is_file() else None
            pages = manuals[q.device]
            if pages is None:
                problems.append(f"{q.device}.pdf not in {pdf_dir}: run askmystuff.fetch")
            else:
                problems += quote_problems(q, pages)
        if problems:
            failing[q.id] = failing.get(q.id, []) + problems
    return failing


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the reference questions' quotes.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--manuals", type=Path, default=DEFAULT_MANUALS)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        questions = load(args.questions)
        devices = {manual.slug for manual in load_manuals(args.manuals)}
    except (OSError, ValueError) as error:  # ManualsError is a ValueError
        print(error, file=sys.stderr)
        return 2
    failing = check(questions, devices, args.pdf_dir)
    for question_id, problems in failing.items():
        for problem in problems:
            print(f"{question_id}: {problem}", file=sys.stderr)
    if failing:
        print(f"{len(failing)} of {len(questions)} questions fail", file=sys.stderr)
        return 1
    print(f"{len(questions)} questions pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
