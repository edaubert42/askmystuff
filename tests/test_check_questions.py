"""The check of the reference questions, through its command line, on a PDF generated here and
read with the ingestion's real extraction; then the real `eval/questions.jsonl` and its subset."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from askmystuff.eval import check_questions
from askmystuff.fetch import load_manuals

ROOT = Path(__file__).parents[1]
PAGES = [
    "Pour changer la langue, ouvrez le menu des réglages et choisissez votre langue préférée.",
    "Nettoyez régulièrement le filtre de l'appareil avec un chiffon doux et légèrement humide.",
    "Débranchez toujours l'appareil du secteur avant toute opération d'entretien ou de réparation.",
]
REFUSAL = "Non trouvé dans le manuel : il ne parle pas de la batterie."


def make_pdf(path: Path) -> None:
    doc = pymupdf.open()
    for text in PAGES:
        page: Any = doc.new_page()
        assert page.insert_textbox(pymupdf.Rect(50, 60, 545, 200), text, fontsize=11) >= 0
    doc.save(path)  # pyright: ignore[reportUnknownMemberType]


def question(**fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "tv-01",
        "device": "tv",
        "question": "Comment changer la langue ?",
        "type": "single",
        "expected_pages": [1],
        "quotes": [{"page": 1, "text": "ouvrez le menu des réglages"}],
        "expected_answer": "Ouvrir le menu des réglages et choisir la langue.",
    }
    return base | fields


@pytest.fixture
def run(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    (tmp_path / "pdf").mkdir()
    make_pdf(tmp_path / "pdf" / "tv.pdf")
    (tmp_path / "manuals.yaml").write_text(
        '- {slug: tv, kind: appliance, brand: Acme, model: M, label: TV, manual_url: "https://example.com/tv.pdf"}\n'
    )

    def _run(*questions: dict[str, Any]) -> tuple[int, str]:
        path = tmp_path / "questions.jsonl"
        path.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions))
        args = ["--questions", str(path), "--manuals", str(tmp_path / "manuals.yaml")]
        code = check_questions.main([*args, "--pdf-dir", str(tmp_path / "pdf")])
        return code, capsys.readouterr().err

    return _run


def test_a_true_quote_passes(run: Any) -> None:
    assert run(question()) == (0, "")


def test_case_and_whitespace_are_ignored(run: Any) -> None:
    quotes = [{"page": 1, "text": "OUVREZ le menu\n  des   Réglages"}]
    assert run(question(quotes=quotes)) == (0, "")


def test_a_quote_from_another_page_fails(run: Any) -> None:
    quotes = [{"page": 1, "text": "avec un chiffon doux"}]  # it is on page 2
    code, err = run(question(quotes=quotes))
    assert code == 1
    assert "tv-01" in err and "page 1" in err


def test_an_unknown_device_fails(run: Any) -> None:
    code, err = run(question(device="toaster"))
    assert code == 1
    assert "tv-01" in err and "toaster" in err


@pytest.mark.parametrize(
    "fields",
    [
        {"type": "single", "expected_pages": [1, 2]},
        {"type": "two_page", "expected_pages": [1]},
        {"type": "two_page", "expected_pages": [1, 1]},
        {"type": "no_answer", "expected_answer": REFUSAL},  # pages and quotes left in
        {"type": "trap", "expected_pages": [], "expected_answer": REFUSAL},  # a quote left in
        {"type": "trap", "expected_pages": [], "quotes": []},  # no refusal expected
        {"type": "tricky"},
        {"expected_pages": [2]},  # the quote's page is not an expected page
    ],
)
def test_a_type_that_does_not_match_its_pages_fails(run: Any, fields: dict[str, Any]) -> None:
    code, err = run(question(**fields))
    assert code == 1
    assert "tv-01" in err


def test_two_pages_each_with_a_quote_and_a_refusal_pass(run: Any) -> None:
    two = question(
        type="two_page",
        expected_pages=[2, 3],
        quotes=[{"page": 2, "text": "chiffon doux"}, {"page": 3, "text": "Débranchez toujours"}],
    )
    no = question(
        id="tv-02", type="no_answer", expected_pages=[], quotes=[], expected_answer=REFUSAL
    )
    trap = no | {"id": "tv-03", "type": "trap"}
    assert run(two, no, trap) == (0, "")


def test_every_failing_question_is_listed(run: Any) -> None:
    bad_quote = question(id="tv-02", quotes=[{"page": 1, "text": "mode avion"}])
    code, err = run(question(), bad_quote, question(id="tv-03", device="toaster"))
    assert code == 1
    assert "tv-02" in err and "tv-03" in err and "tv-01" not in err


# The real reference set.
QUESTIONS = check_questions.load(ROOT / "eval/questions.jsonl")
SUBSET = (ROOT / "eval/ci_subset.txt").read_text().split()
DEVICES = {m.slug for m in load_manuals(ROOT / "data/manuals.yaml")}


def test_each_device_has_10_single_5_two_page_5_no_answer_5_trap() -> None:
    assert {q.device for q in QUESTIONS} == DEVICES
    for device in DEVICES:
        types = Counter(q.type for q in QUESTIONS if q.device == device)
        assert types == {"single": 10, "two_page": 5, "no_answer": 5, "trap": 5}, device
    assert len({q.id for q in QUESTIONS}) == len(QUESTIONS) == 200


def test_every_reference_question_has_the_shape_of_its_type() -> None:
    assert {q.id: check_questions.shape_problems(q, DEVICES) for q in QUESTIONS} == {
        q.id: [] for q in QUESTIONS
    }


def test_the_ci_subset_has_15_known_ids_every_type_and_every_device_but_the_car() -> None:
    # With the car's 396 chunks, CI's ingestion would exceed the free tier's 1,000 texts a day.
    by_id = {q.id: q for q in QUESTIONS}
    assert len(set(SUBSET)) == len(SUBSET) == 15
    assert set(SUBSET) <= set(by_id)
    assert {by_id[i].device for i in SUBSET} == DEVICES - {"dacia-duster"}
    assert {by_id[i].type for i in SUBSET} == {"single", "two_page", "no_answer", "trap"}
