"""recall@5 of the retrieval on the reference questions.

`recall_at_k` is tested on hand-made cases. The command runs on a real Postgres with a few chunks
made by hand and a fake embedder behind `llm.embed`: only the model call is replaced, the SQL, the
fusion and the files written are real.
"""

import json
from datetime import date
from pathlib import Path
from typing import Any

import psycopg
import pytest
from test_retrieval import FakeEmbedder, Manual, vec  # pyright: ignore[reportUnknownVariableType]

from askmystuff import llm
from askmystuff.eval.retrieval import main, recall_at_k

# --- criterion 1: recall_at_k -------------------------------------------------------------------


def test_recall_is_1_when_an_expected_page_is_in_the_first_k() -> None:
    assert recall_at_k([12], [3, 12, 7], 5) == 1
    assert recall_at_k([12, 13], [3, 13, 7], 5) == 1  # one of two expected pages is enough


def test_recall_is_0_when_no_expected_page_is_in_the_first_k() -> None:
    assert recall_at_k([12], [3, 4, 7], 5) == 0
    assert recall_at_k([12], [], 5) == 0


def test_recall_looks_only_at_the_first_k_pages() -> None:
    pages = [1, 2, 3, 4, 5, 12]
    assert recall_at_k([5], pages, 5) == 1
    assert recall_at_k([12], pages, 5) == 0
    assert recall_at_k([12], pages, 6) == 1
    assert recall_at_k([3], pages, 2) == 0


# --- criteria 2 to 4: the command ---------------------------------------------------------------

REFUSAL = "Non trouvé dans le manuel : il ne parle pas de cela."


def question(id: str, type: str, text: str, pages: list[int], device: str = "phone") -> str:
    return json.dumps(
        {
            "id": id,
            "device": device,
            "question": text,
            "type": type,
            "expected_pages": pages,
            "quotes": [{"page": p, "text": "x"} for p in pages],
            "expected_answer": REFUSAL if not pages else "x",
        }
    )


QUESTIONS = [
    # Page 40 has the word but a far vector (vector rank 7): full-text finds it, vector does not.
    question("phone-1", "single", "antenne", [40]),
    # No word of this question is in any chunk: only the vector search answers (page 1 is nearest).
    question("phone-2", "single", "zzz", [1]),
    question("phone-3", "two_page", "antenne", [40, 99]),
    # Without an expected page, a question has no recall: it stays out of the numbers.
    question("phone-4", "no_answer", "antenne", []),
]


@pytest.fixture
def database(migrated: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(llm, "embed", FakeEmbedder(vec(1.0)))
    monkeypatch.setenv("DATABASE_URL", migrated)
    conn = psycopg.connect(migrated, autocommit=True)
    manual = Manual(conn, "phone")
    for page in range(1, 7):
        manual.chunk(page, "rien", vec(1.0, page))
    manual.chunk(40, "antenne", vec(1.0, 40.0))
    conn.close()
    return migrated


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    questions = tmp_path / "questions.jsonl"
    questions.write_text("\n".join(QUESTIONS) + "\n")
    subset = tmp_path / "subset.txt"
    subset.write_text("phone-1\nphone-2\n")
    return {"questions": questions, "subset": subset, "out": tmp_path / "results"}


def run(files: dict[str, Path], *extra: str) -> int:
    args = ["--questions", str(files["questions"]), "--subset-file", str(files["subset"])]
    return main([*args, "--out", str(files["out"]), *extra])


def results(files: dict[str, Path]) -> dict[str, Any]:
    [path] = files["out"].glob("*-retrieval.json")
    assert path.name == f"{date.today().isoformat()}-retrieval.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_it_prints_recall_overall_and_per_type_for_the_three_searches(
    database: str, files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(files) == 0

    out = capsys.readouterr().out
    assert "recall@5" in out
    lines = {line.split("|")[1].strip(): line for line in out.splitlines() if line.startswith("|")}
    # hybrid finds all 3 questions with pages, vector only the one on page 1, full-text two.
    assert [c.strip() for c in lines["hybrid"].split("|")[2:-1]] == ["1.00", "1.00", "1.00"]
    assert [c.strip() for c in lines["vector"].split("|")[2:-1]] == ["0.33", "0.50", "0.00"]
    assert [c.strip() for c in lines["full-text"].split("|")[2:-1]] == ["0.67", "0.50", "1.00"]
    assert "overall" in out
    assert "single" in out
    assert "two_page" in out
    assert "no_answer" not in out


def test_it_writes_the_retrieved_pages_and_the_hit_of_each_question(
    database: str, files: dict[str, Path]
) -> None:
    run(files)

    by_id = {q["id"]: q for q in results(files)["questions"]}
    assert set(by_id) == {"phone-1", "phone-2", "phone-3", "phone-4"}
    first = by_id["phone-1"]
    assert first["type"] == "single"
    assert first["expected_pages"] == [40]
    assert first["hybrid"] == {"pages": [40, 1, 2, 3, 4], "hit": True}
    assert first["vector"] == {"pages": [1, 2, 3, 4, 5], "hit": False}
    assert first["full-text"] == {"pages": [40], "hit": True}
    second = by_id["phone-2"]
    assert second["vector"]["hit"] is True
    assert second["full-text"] == {"pages": [], "hit": False}
    # A question without expected page keeps its pages but has no hit.
    assert by_id["phone-4"]["hybrid"]["hit"] is None
    assert by_id["phone-4"]["hybrid"]["pages"] == [40, 1, 2, 3, 4]


def test_it_writes_the_recall_and_the_number_of_questions(
    database: str, files: dict[str, Path]
) -> None:
    run(files)

    data = results(files)
    assert data["k"] == 5
    assert data["questions_count"] == {"overall": 3, "single": 2, "two_page": 1}
    assert data["recall"]["hybrid"] == {"overall": 1.0, "single": 1.0, "two_page": 1.0}
    assert data["recall"]["vector"]["overall"] == pytest.approx(1 / 3)
    assert data["recall"]["full-text"]["two_page"] == 1.0


def test_it_writes_a_markdown_table_next_to_the_json(database: str, files: dict[str, Path]) -> None:
    run(files)

    [path] = files["out"].glob("*-retrieval.md")
    assert path.name == f"{date.today().isoformat()}-retrieval.md"
    text = path.read_text(encoding="utf-8")
    assert "| search | overall | single | two_page |" in text
    assert "| hybrid | 1.00 | 1.00 | 1.00 |" in text
    assert "| vector | 0.33 | 0.50 | 0.00 |" in text


def test_the_ci_subset_runs_only_the_questions_it_lists(
    database: str, files: dict[str, Path]
) -> None:
    assert run(files, "--subset", "ci") == 0

    data = results(files)
    assert [q["id"] for q in data["questions"]] == ["phone-1", "phone-2"]
    assert data["subset"] == "ci"
    assert data["questions_count"] == {"overall": 2, "single": 2}
    assert data["recall"]["vector"] == {"overall": 0.5, "single": 0.5}
    assert "two_page" not in data["recall"]["hybrid"]


def test_without_subset_every_question_runs(database: str, files: dict[str, Path]) -> None:
    run(files)

    assert len(results(files)["questions"]) == 4
    assert results(files)["subset"] is None


def test_a_subset_id_that_is_no_question_is_an_error(
    database: str, files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    files["subset"].write_text("phone-1\nnope-9\n")

    assert run(files, "--subset", "ci") == 2

    assert "nope-9" in capsys.readouterr().err
    assert not files["out"].exists()
