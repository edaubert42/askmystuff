"""The benchmark: `rag` against `full` on four hand-made questions, on a real Postgres.

Only the model calls are replaced: `llm.embed`, `llm.complete` (the answers; a clock moves by the
latency each reply declares) and the judge. The SQL, the retrieval, the files and the numbers are
real. Page 40 holds the word "antenne"; pages 1 to 6 hold nothing, the nearest by vector first.
"""

import json
import os
import time
from datetime import date
from pathlib import Path
from typing import Any

import psycopg
import pytest
from test_retrieval import FakeEmbedder, Manual, vec  # pyright: ignore[reportUnknownVariableType]

from askmystuff import llm
from askmystuff.ask.prompt import Excerpt
from askmystuff.eval import run as bench
from askmystuff.eval.judge import Verdict
from askmystuff.eval.run import main
from askmystuff.llm import Completion, ContextOverflow

REFUSAL = "Non trouvé dans le manuel : il ne parle pas de cela."
IDS = ("phone-1", "phone-2", "phone-3", "phone-4")
Reply = tuple[str, float, float] | Exception  # the text, the cost and the latency of an answer


def question(id: str, type: str, text: str, pages: list[int]) -> str:
    return json.dumps(
        {
            "id": id,
            "device": "phone",
            "question": text,
            "type": type,
            "expected_pages": pages,
            "quotes": [{"page": p, "text": "x"} for p in pages],
            "expected_answer": REFUSAL if not pages else "x",
        }
    )


QUESTIONS = [
    question("phone-1", "single", "antenne", [40]),  # the full-text search finds page 40
    question("phone-2", "single", "zzz", [1]),  # only the vector search answers: page 1 is nearest
    question("phone-3", "single", "antenne", [99]),  # page 99 is never retrieved
    question("phone-4", "no_answer", "antenne", []),
]
REPLIES: dict[str, list[Reply]] = {
    "rag": [
        ("Antenne en haut [phone p.40]", 0.01, 1.0),
        ("Page un [phone p.1]", 0.02, 2.0),
        ("Mauvaise page [phone p.1]", 0.03, 3.0),
        ("NOT_FOUND", 0.04, 4.0),
    ],
    "full": [
        ("Antenne en haut, voir [phone p.40]", 0.10, 5.0),
        ContextOverflow("Prompt is too long"),
        ("Pas la bonne [phone p.2]", 0.30, 7.0),
        ("Inventé [phone p.1]", 0.20, 9.0),
    ],
}
# What the judge says of each answer: (correct, faithful).
VERDICTS = {
    "Antenne en haut [phone p.40]": (True, True),
    "Page un [phone p.1]": (True, True),
    "Mauvaise page [phone p.1]": (False, True),
    "NOT_FOUND": (True, True),
    "Antenne en haut, voir [phone p.40]": (True, True),
    "Pas la bonne [phone p.2]": (False, False),
    "Inventé [phone p.1]": (False, True),
}


class FakeModel:
    """`llm.complete`: the mode is told by the number of excerpts in the prompt (rag 5, full 7)."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.replies: dict[str, list[Reply]] = {}
        self.reset()

    def reset(self, rag: dict[int, Reply] | None = None) -> None:
        self.replies = {mode: list(items) for mode, items in REPLIES.items()}
        for index, reply in (rag or {}).items():
            self.replies["rag"][index] = reply

    def perf_counter(self) -> float:
        return self.now

    def __call__(self, system: str, prompt: str, **_: Any) -> Completion:
        reply = self.replies["rag" if prompt.count("<excerpt ") == 5 else "full"].pop(0)
        if isinstance(reply, Exception):
            raise reply
        text, cost, latency = reply
        self.now += latency
        return Completion(text, 100, 10, cost, latency, "fake-model")


class FakeJudge:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[int]]] = []

    def __call__(
        self, question: str, expected: str, answer: str, excerpts: list[Excerpt], **_: Any
    ) -> Verdict:
        self.calls.append((answer, [e.page for e in excerpts]))
        return Verdict(*VERDICTS[answer], "because")


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> FakeJudge:
    fake = FakeJudge()
    monkeypatch.setattr(bench, "judge", fake)
    return fake


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr(llm, "complete", fake)
    monkeypatch.setattr(time, "perf_counter", fake.perf_counter)
    return fake


@pytest.fixture
def database(migrated: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(llm, "embed", FakeEmbedder(vec(1.0)))
    monkeypatch.setenv("DATABASE_URL", migrated)
    monkeypatch.setenv("ASKMYSTUFF_LLM", "claude_cli")
    with psycopg.connect(migrated, autocommit=True) as conn:
        manual = Manual(conn, "phone")
        for page in range(1, 7):
            manual.chunk(page, "rien", vec(1.0, page))
        manual.chunk(40, "antenne", vec(1.0, 40.0))
    return migrated


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    (tmp_path / "questions.jsonl").write_text("\n".join(QUESTIONS) + "\n")
    (tmp_path / "subset.txt").write_text("phone-1\nphone-3\n")
    return {
        "questions": tmp_path / "questions.jsonl",
        "subset": tmp_path / "subset.txt",
        "out": tmp_path / "results",
    }


def run(files: dict[str, Path], *extra: str) -> int:
    args = ["--questions", str(files["questions"]), "--subset-file", str(files["subset"])]
    return main([*args, "--out", str(files["out"]), *extra])


def written(files: dict[str, Path], suffix: str = "jsonl") -> Path:
    [path] = files["out"].glob(f"*.{suffix}")
    assert path.name == f"{date.today().isoformat()}-claude_cli.{suffix}"
    return path


def rows(files: dict[str, Path]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in written(files).read_text(encoding="utf-8").splitlines()]


def cells(table: str) -> dict[str, list[str]]:
    """The rows of a Markdown table: the metric, then one cell per column."""
    lines = [line.split("|") for line in table.splitlines() if line.startswith("|")]
    return {parts[1].strip(): [c.strip() for c in parts[2:-1]] for parts in lines}


@pytest.fixture
def ran(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path]
) -> dict[str, Path]:
    assert run(files) == 0  # both modes by default
    return files


# --- criterion 1: a row per question and mode ----------------------------------------------------


def test_it_writes_a_row_per_question_and_mode_with_what_was_measured(ran: dict[str, Path]) -> None:
    got = rows(ran)

    assert [(r["id"], r["mode"]) for r in got] == [(q, m) for m in ("rag", "full") for q in IDS]
    first, refusal = got[0], got[3]
    assert (first["answer"], first["citations"]) == (
        "Antenne en haut [phone p.40]",
        [["phone", 40]],
    )
    assert (first["refused"], first["verdict"]["correct"], first["verdict"]["faithful"]) == (
        False,
        True,
        True,
    )
    assert first["timings"]["total_s"] == 1.0
    assert (first["input_tokens"], first["output_tokens"], first["cost_usd"]) == (100, 10, 0.01)
    assert (refusal["refused"], refusal["citations"]) == (True, [])


def test_the_judge_reads_the_retrieved_chunks_in_rag_and_the_cited_pages_in_full(
    ran: dict[str, Path], judge: FakeJudge
) -> None:
    seen = dict(judge.calls)

    assert seen["Antenne en haut [phone p.40]"] == [40, 1, 2, 3, 4]
    assert seen["Antenne en haut, voir [phone p.40]"] == [40]


def test_the_ci_subset_and_one_mode_ask_only_what_they_name(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path]
) -> None:
    model.replies["rag"] = REPLIES["rag"][::2]

    assert run(files, "--mode", "rag", "--subset", "ci") == 0

    assert [(r["id"], r["mode"]) for r in rows(files)] == [("phone-1", "rag"), ("phone-3", "rag")]


# --- criterion 2: the table ----------------------------------------------------------------------


def test_the_table_has_a_column_per_mode_and_the_noise_line_under_it(ran: dict[str, Path]) -> None:
    text = written(ran, "md").read_text(encoding="utf-8")

    table = cells(text)
    assert table["metric"] == ["rag", "full"]
    assert table["questions"] == ["4", "4"]
    assert table["answered"] == ["4", "3"]
    assert table["context_overflow"] == ["0", "1"]
    assert table["correctness"] == ["0.75", "0.33"]  # of the answered questions
    assert table["faithfulness"] == ["1.00", "0.67"]
    assert table["correct refusals"] == ["1.00", "0.00"]  # the one no_answer question
    assert table["recall@5"] == ["0.67", "-"]  # phone-4 has no expected page; full has no search
    assert table["median latency (s)"] == ["2.50", "7.00"]
    assert table["p95 latency (s)"] == ["4.00", "9.00"]
    assert table["median cost ($)"] == ["0.0250", "0.2000"]
    assert text.strip().splitlines()[-1] == "With 40 questions, a 1 or 2 point gap is noise."


def test_the_table_is_printed(
    database: str,
    model: FakeModel,
    judge: FakeJudge,
    files: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(files)

    assert written(files, "md").read_text(encoding="utf-8") in capsys.readouterr().out


# --- criterion 3: a manual too long, a failed call -----------------------------------------------


def test_a_manual_too_long_for_the_context_is_recorded_and_the_run_goes_on(
    ran: dict[str, Path],
) -> None:
    got = {(r["id"], r["mode"]): r for r in rows(ran)}

    overflow = got[("phone-2", "full")]
    assert (overflow["status"], overflow["answer"], overflow["verdict"]) == (
        "context_overflow",
        None,
        None,
    )
    assert [got[(q, "full")]["status"] for q in IDS] == ["ok", "context_overflow", "ok", "ok"]


def test_another_failed_model_call_is_an_error_row_and_the_run_goes_on(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path]
) -> None:
    model.replies["rag"][1] = llm.LLMError("Gemini API failed with HTTP 503")

    assert run(files, "--mode", "rag") == 0

    got = rows(files)
    assert [r["status"] for r in got] == ["ok", "error", "ok", "ok"]
    assert "HTTP 503" in got[1]["error"]


# --- issue #111: --resume -------------------------------------------------------------------------


def test_resume_asks_again_only_the_failed_questions_and_writes_a_whole_run(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path], tmp_path: Path
) -> None:
    model.replies["rag"][1] = llm.LLMError("Gemini API failed with HTTP 429")
    assert run(files) == 0
    first = rows(files)
    judge.calls.clear()
    model.replies = {"rag": [REPLIES["rag"][1]], "full": []}  # another call would fail the test

    second = {**files, "out": tmp_path / "second"}
    assert run(second, "--resume", str(written(files))) == 0

    got = {(r["id"], r["mode"]): r for r in rows(second)}
    assert [answer for answer, _ in judge.calls] == ["Page un [phone p.1]"]
    assert got[("phone-2", "rag")]["status"] == "ok"
    assert got[("phone-2", "full")]["status"] == "context_overflow"  # an outcome, not a failure
    assert len(rows(second)) == len(got) == len(first) == 8
    assert cells(written(second, "md").read_text())["answered"] == ["4", "3"]


def test_an_interrupted_run_keeps_what_it_measured(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path]
) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> Completion:
        if len(judge.calls) == 2:
            raise KeyboardInterrupt
        return model(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(llm, "complete", interrupted)
        run(files)

    assert [r["id"] for r in rows(files)] == ["phone-1", "phone-2"]


# --- criterion 4: --compare ----------------------------------------------------------------------


def compare(
    ran: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[int, dict[str, list[str]]]:
    """Run again into another folder, compare with the first run, parse the differences."""
    code = run({**ran, "out": tmp_path / "second"}, "--compare", str(written(ran)))
    return code, cells(capsys.readouterr().out.split("difference with")[1])


def test_compare_prints_the_difference_of_each_metric_and_exits_0_when_none_dropped(
    ran: dict[str, Path],
    model: FakeModel,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model.reset(rag={1: ("Page un, je crois [phone p.1]", 0.05, 2.0)})
    monkeypatch.setitem(VERDICTS, "Page un, je crois [phone p.1]", (False, False))

    code, diff = compare(ran, tmp_path, capsys)

    assert code == 0  # recall and refusals are unchanged; correctness fell
    assert diff["correctness"] == ["-0.25", "+0.00"]
    assert diff["faithfulness"] == ["-0.25", "+0.00"]
    assert diff["recall@5"] == ["+0.00", "-"]
    assert diff["correct refusals"] == ["+0.00", "+0.00"]
    assert diff["median cost ($)"] == ["+0.0100", "+0.0000"]


def test_compare_exits_1_when_correct_refusals_dropped(
    ran: dict[str, Path],
    model: FakeModel,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model.reset(rag={3: ("Inventé [phone p.1]", 0.04, 4.0)})

    code, diff = compare(ran, tmp_path, capsys)

    assert code == 1
    assert diff["correct refusals"] == ["-1.00", "+0.00"]


def test_compare_exits_1_when_recall_dropped(
    ran: dict[str, Path],
    model: FakeModel,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model.reset()
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        conn.execute("UPDATE chunks SET text = 'rien'")  # page 40 loses its word

    code, diff = compare(ran, tmp_path, capsys)

    assert code == 1
    assert diff["recall@5"][0].startswith("-")


def test_compare_exits_1_when_every_question_failed_and_nothing_is_measured_any_more(
    ran: dict[str, Path],
    model: FakeModel,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model.reset(rag={i: llm.LLMError("Gemini API failed with HTTP 503") for i in range(4)})

    code, diff = compare(ran, tmp_path, capsys)

    assert code == 1
    assert diff["answered"] == ["-4", "+0"]
    assert diff["recall@5"] == ["-", "-"]  # nothing to subtract, but a drop all the same


def test_an_earlier_file_that_is_not_a_result_is_an_error_before_anything_is_asked(
    database: str,
    model: FakeModel,
    judge: FakeJudge,
    files: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "bad.jsonl").write_text("not json\n")

    assert run(files, "--compare", str(tmp_path / "bad.jsonl")) == 2

    assert "bad.jsonl" in capsys.readouterr().err
    assert judge.calls == [] and not files["out"].exists()


# --- issue #33: the command of CI, its comment and its exit code ---------------------------------


def ci(files: dict[str, Path], name: str, *extra: str) -> int:
    """`--subset ci --comment`, the CI subset being every question here, into its own folder."""
    subset = files["out"].parent / "every_question.txt"
    subset.write_text("\n".join(IDS) + "\n")
    out = files["out"].parent / name
    args = ["--questions", str(files["questions"]), "--subset-file", str(subset), "--out", str(out)]
    return main([*args, "--subset", "ci", "--comment", str(out.with_suffix(".comment.md")), *extra])


def ci_baseline(files: dict[str, Path], model: FakeModel) -> str:
    """The baseline, written by the command of CI without `--compare`; the model is ready again."""
    assert ci(files, "baseline") == 0
    model.reset()
    [path] = (files["out"].parent / "baseline").glob("*.jsonl")
    return str(path)


def comment(files: dict[str, Path], name: str) -> str:
    return (files["out"].parent / f"{name}.comment.md").read_text(encoding="utf-8")


def sections(text: str) -> dict[str, dict[str, list[str]]]:
    """The comment's table of each mode: metric -> [baseline, this run, difference]."""
    return {part.split("\n", 1)[0].strip(): cells(part) for part in text.split("### ")[1:]}


def test_the_baseline_is_a_results_file_of_the_ci_subset_written_without_compare(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path]
) -> None:
    baseline = ci_baseline(files, model)

    got = [json.loads(line) for line in Path(baseline).read_text(encoding="utf-8").splitlines()]
    assert [(r["id"], r["mode"]) for r in got] == [(q, m) for m in ("rag", "full") for q in IDS]
    table = sections(comment(files, "baseline"))["rag"]
    assert table["correctness"] == ["-", "0.75", "-"]  # nothing to compare with yet


def test_a_question_left_unmeasured_fails_the_check_even_when_the_others_did_not_drop(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path]
) -> None:
    """Issue #126: the first run on GitHub was green with 10 of its 15 `rag` questions in error."""
    baseline = ci_baseline(files, model)
    # phone-3, whose page is never retrieved: without it, recall@5 even looks better.
    quota = llm.LLMError("Gemini API failed with HTTP 429")

    model.reset(rag={2: quota})
    assert ci(files, "pr", "--compare", baseline) == 1
    assert "1 question not measured" in comment(files, "pr")
    assert "No drop" not in comment(files, "pr")

    model.reset(rag={2: quota})
    assert ci(files, "next-baseline") == 1  # nor can it become the baseline


def test_the_comment_holds_each_metric_its_baseline_the_difference_and_the_noise_warning(
    database: str,
    model: FakeModel,
    judge: FakeJudge,
    files: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = ci_baseline(files, model)
    model.reset(rag={1: ("Page un, je crois [phone p.1]", 0.05, 2.0)})
    monkeypatch.setitem(VERDICTS, "Page un, je crois [phone p.1]", (False, False))

    assert ci(files, "pr", "--compare", baseline) == 0

    text = comment(files, "pr")
    rag, full = sections(text)["rag"], sections(text)["full"]
    assert rag["metric"] == ["baseline", "this run", "difference"]
    assert rag["correctness"] == ["0.75", "0.50", "-0.25"]
    assert rag["faithfulness"] == ["1.00", "0.75", "-0.25"]
    assert rag["recall@5"] == ["0.67", "0.67", "+0.00"]
    assert rag["correct refusals"] == ["1.00", "1.00", "+0.00"]
    assert rag["median cost ($)"] == ["0.0250", "0.0350", "+0.0100"]
    assert full["context_overflow"] == ["1", "1", "+0"]
    assert full["recall@5"] == ["-", "-", "-"]
    assert "With 40 questions, a 1 or 2 point gap is noise." in text
    assert "No drop" in text


def test_an_equal_run_passes(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path]
) -> None:
    baseline = ci_baseline(files, model)

    assert ci(files, "pr", "--compare", baseline) == 0


def test_a_better_run_passes(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path]
) -> None:
    with psycopg.connect(database, autocommit=True) as conn:
        conn.execute("UPDATE chunks SET text = 'rien' WHERE page = 40")  # recall falls...
        model.reset(rag={3: ("Inventé [phone p.1]", 0.04, 4.0)})  # ...and refusals too
        baseline = ci_baseline(files, model)
        conn.execute("UPDATE chunks SET text = 'antenne' WHERE page = 40")

    assert ci(files, "pr", "--compare", baseline) == 0

    rag = sections(comment(files, "pr"))["rag"]
    assert rag["recall@5"][2].startswith("+") and rag["recall@5"][2] != "+0.00"
    assert rag["correct refusals"] == ["0.00", "1.00", "+1.00"]


def test_a_drop_in_recall_fails_and_the_comment_says_so(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path]
) -> None:
    baseline = ci_baseline(files, model)
    with psycopg.connect(database, autocommit=True) as conn:
        conn.execute("UPDATE chunks SET text = 'rien'")  # page 40 loses its word

    assert ci(files, "pr", "--compare", baseline) == 1

    text = comment(files, "pr")
    assert sections(text)["rag"]["recall@5"][2].startswith("-")
    assert "Dropped: rag recall@5" in text


def test_a_drop_in_correct_refusals_fails_and_the_comment_says_so(
    database: str, model: FakeModel, judge: FakeJudge, files: dict[str, Path]
) -> None:
    baseline = ci_baseline(files, model)
    model.reset(rag={3: ("Inventé [phone p.1]", 0.04, 4.0)})

    assert ci(files, "pr", "--compare", baseline) == 1

    text = comment(files, "pr")
    assert sections(text)["rag"]["correct refusals"] == ["1.00", "0.00", "-1.00"]
    assert "Dropped: rag correct refusals" in text
