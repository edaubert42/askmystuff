"""recall@5 of the retrieval on the reference questions: how often an expected page is among the
5 chunks it returns.

Usage: uv run python -m askmystuff.eval.retrieval [--subset ci] [--questions F] [--out DIR]

Each question goes through `retrieve()` once, asking for every chunk either search found, with its
rank in each. The 5 best of the fused list are the hybrid search; the 5 best by vector rank, and by
full-text rank, are the vector-only and full-text-only searches. A question without an expected
page (`no_answer`, `trap`) has no recall: it is listed in the results with no hit and left out of
every recall. Prints a table, and writes `DIR/<YYYY-MM-DD>-retrieval.json` (per question: the pages
and the hit of each search) and `DIR/<YYYY-MM-DD>-retrieval.md` (the table). Needs the ingested
database (`DATABASE_URL`) and `GOOGLE_API_KEY` for the questions' embeddings.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from askmystuff.eval.check_questions import DEFAULT_QUESTIONS, ROOT, Question, load
from askmystuff.retrieval import LIST_SIZE, Hit, retrieve

__all__ = ["main", "recall_at_k"]

K = 5
DEFAULT_SUBSET = ROOT / "eval" / "ci_subset.txt"
DEFAULT_OUT = ROOT / "eval" / "results"

# Each search ranks the hits its own way: the fused order, the vector rank, the full-text rank.
SEARCHES: dict[str, Callable[[list[Hit]], list[Hit]]] = {
    "hybrid": lambda hits: hits,
    "vector": lambda hits: sorted(
        (h for h in hits if h.vector_rank is not None), key=lambda h: h.vector_rank or 0
    ),
    "full-text": lambda hits: sorted(
        (h for h in hits if h.text_rank is not None), key=lambda h: h.text_rank or 0
    ),
}


def recall_at_k(expected_pages: Sequence[int], retrieved_pages: Sequence[int], k: int) -> int:
    """1 when any expected page is among the first `k` retrieved pages, else 0."""
    return int(any(page in expected_pages for page in retrieved_pages[:k]))


def evaluate(question: Question) -> dict[str, Any]:
    """The pages each search returns for a question, and whether they hit."""
    # The union of the two lists of LIST_SIZE chunks is at most twice that: nothing is cut off.
    hits = retrieve(question.device, question.question, k=2 * LIST_SIZE)
    row: dict[str, Any] = {
        "id": question.id,
        "device": question.device,
        "type": question.type,
        "expected_pages": question.expected_pages,
    }
    for name, search in SEARCHES.items():
        pages = [hit.page for hit in search(hits)[:K]]
        hit = (
            bool(recall_at_k(question.expected_pages, pages, K))
            if question.expected_pages
            else None
        )
        row[name] = {"pages": pages, "hit": hit}
    return row


def summarize(rows: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, dict[str, float]]]:
    """How many questions have an expected page, overall and by type, and each search's recall."""
    scored = [row for row in rows if row["expected_pages"]]
    types = sorted({row["type"] for row in scored})
    groups = {"overall": scored} | {t: [r for r in scored if r["type"] == t] for t in types}
    counts = {name: len(group) for name, group in groups.items()}
    recall = {
        search: {
            name: sum(row[search]["hit"] for row in group) / len(group)
            for name, group in groups.items()
            if group
        }
        for search in SEARCHES
    }
    return counts, recall


def table(counts: dict[str, int], recall: dict[str, dict[str, float]]) -> str:
    columns = list(counts)
    lines = [
        "| search | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
        "| questions | " + " | ".join(str(counts[c]) for c in columns) + " |",
    ]
    lines += [
        f"| {search} | "
        + " | ".join((f"{values[c]:.2f}" if c in values else "-") for c in columns)
        + " |"
        for search, values in recall.items()
    ]
    return "\n".join(lines) + "\n"


def select(questions: list[Question], subset_file: Path) -> list[Question]:
    """The questions whose id is listed in the subset file; ValueError names an unknown id."""
    wanted = subset_file.read_text(encoding="utf-8").split()
    known = {q.id for q in questions}
    if unknown := [i for i in wanted if i not in known]:
        raise ValueError(f"{subset_file}: no such question: {', '.join(unknown)}")
    return [q for q in questions if q.id in set(wanted)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="recall@5 of the retrieval, three ways.")
    parser.add_argument("--subset", choices=["ci"], help="only the questions of the CI subset")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--subset-file", type=Path, default=DEFAULT_SUBSET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where the results go")
    args = parser.parse_args(argv)
    try:
        questions = load(args.questions)
        if args.subset:
            questions = select(questions, args.subset_file)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    rows = [evaluate(question) for question in questions]
    counts, recall = summarize(rows)
    markdown = table(counts, recall)
    day = date.today().isoformat()
    results = {
        "date": day,
        "k": K,
        "subset": args.subset,
        "questions_count": counts,
        "recall": recall,
        "questions": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    (args.out / f"{day}-retrieval.json").write_text(text, encoding="utf-8")
    (args.out / f"{day}-retrieval.md").write_text(markdown, encoding="utf-8")
    print(f"recall@{K} on {counts['overall']} questions with an expected page\n")
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
