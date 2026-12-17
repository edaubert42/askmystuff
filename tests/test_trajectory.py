"""The trajectory evaluation: which tools the agent called, on which device, in how many steps.

Scores are checked on scripted steps; then the command runs the real agent loop on the reference
questions against a real Postgres, with only the model replaced: it replies a script chosen by the
device of the question it reads.
"""

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from injection.manuals import add_manual, fixed_embed

from askmystuff import llm
from askmystuff.agent import Step
from askmystuff.eval.check_questions import DEFAULT_QUESTIONS, load
from askmystuff.eval.trajectory import Score, main, score
from askmystuff.fetch import DEFAULT_MANUALS, load_manuals
from askmystuff.llm import Completion, LLMError

PRINTER, TV, SOUNDBAR = "epson-ecotank-et-2830", "philips-tv-8501", "philips-soundbar-tab5201"
QUESTIONS = load(DEFAULT_QUESTIONS)
SUBSET = (DEFAULT_QUESTIONS.parent / "ci_subset.txt").read_text().split()
MANUALS = {m.slug: m for m in load_manuals(DEFAULT_MANUALS)}


def search(device: str, error: str | None = None) -> Step:
    return Step("search_manual", {"device": device, "query": "voyant"}, 900, error)


LIST = Step("list_devices", {}, 400)


# --- criterion 3: scripted agent steps give the expected scores -----------------------------------


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([search(PRINTER)], Score(True, True, 1)),
        ([LIST, search(PRINTER), search(PRINTER)], Score(True, True, 3)),
        ([search(TV), search(PRINTER)], Score(True, False, 2)),  # also searched another device
        ([LIST, search(TV)], Score(False, False, 2)),
        ([], Score(False, True, 0)),  # never searched: no wrong device, but not the right tool
        ([LIST], Score(False, True, 1)),
        ([search(PRINTER, error="bad arguments")], Score(False, True, 1)),  # the search failed
        ([search("fridge", error="unknown device 'fridge'")], Score(False, False, 1)),
        ([Step("remember_device", {"device": TV}, 50, "no user")], Score(False, False, 1)),
    ],
)
def test_scripted_steps_give_the_expected_scores(steps: list[Step], expected: Score) -> None:
    assert score(PRINTER, steps) == expected


# --- criteria 1 and 2: the command, its JSON file and its table -----------------------------------


def call(tool: str, **arguments: str) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


# What the model does on a question about each device; any other device: one right search.
SCRIPTS = {
    PRINTER: [call("list_devices"), call("search_manual", device=PRINTER, query="encre"), "Ok"],
    TV: [
        call("search_manual", device=SOUNDBAR, query="télécommande"),
        call("search_manual", device=TV, query="télécommande"),
        "NOT_FOUND",
    ],
    SOUNDBAR: ["NOT_FOUND"],  # answers without a tool
}


class DeviceScriptedModel:
    """Stands in for `llm.complete`: finds the reference question in the prompt, and replies the
    script of its device, one reply per tool result already in the prompt."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.first_prompts: dict[str, str] = {}  # question id: the first prompt it was asked in
        self.fail_on = fail_on

    def complete(self, system: str, prompt: str, model: str | None = None) -> Completion:
        question = next(q for q in QUESTIONS if q.question in prompt)
        if question.id == self.fail_on:
            raise LLMError("the model is down")
        self.first_prompts.setdefault(question.id, prompt)
        script = SCRIPTS.get(
            question.device,
            [call("search_manual", device=question.device, query="question"), "NOT_FOUND"],
        )
        return Completion(script[prompt.count("<tool_result")], 900, 40, 0.001, 0.0, "fake")


@pytest.fixture
def model(migrated: str, monkeypatch: pytest.MonkeyPatch) -> DeviceScriptedModel:
    """Every device of `data/manuals.yaml` in the database, with one page each."""
    monkeypatch.setenv("DATABASE_URL", migrated)
    for m in MANUALS.values():
        add_manual(migrated, m.slug, (m.brand, m.model, m.label), {1: ("Aide", "Page d'aide")})
    scripted = DeviceScriptedModel()
    monkeypatch.setattr(llm, "complete", scripted.complete)
    monkeypatch.setattr(llm, "embed", fixed_embed)
    return scripted


def results(out: Path) -> Any:
    return json.loads((out / f"{date.today().isoformat()}-trajectory.json").read_text())


def test_the_ci_subset_scores_each_question_and_writes_the_dated_file_and_a_table(
    model: DeviceScriptedModel, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--subset", "ci", "--out", str(tmp_path)]) == 0

    data = results(tmp_path)
    runs = {q["id"]: q for q in data["questions"]}
    assert list(runs) == SUBSET
    devices = {q.id: q.device for q in QUESTIONS}
    expected = {
        PRINTER: (True, True, 2),
        TV: (True, False, 2),
        SOUNDBAR: (False, True, 0),
    }
    for qid, run in runs.items():
        device = devices[qid]
        assert run["device"] == device
        scores = (run["right_tool"], run["right_device"], run["steps"])
        assert scores == expected.get(device, (True, True, 1)), qid
        # The device is named in the question the agent gets.
        manual = MANUALS[device]
        assert f"{manual.brand} {manual.model}" in model.first_prompts[qid]
        assert f"{manual.brand} {manual.model}" in run["asked"]
    tv_run = runs["philips-tv-8501-1"]
    assert [c["arguments"]["device"] for c in tv_run["calls"]] == [SOUNDBAR, TV]
    # 2 soundbar questions without a search, 2 TV questions that searched the soundbar too;
    # steps sorted: 0, 0, 1 x 8, 2 x 5.
    assert data["summary"] == {
        "questions": 15,
        "right_tool": 13,
        "right_device": 13,
        "median_steps": 1,
        "errors": 0,
    }
    assert data["subset"] == "ci"

    out = capsys.readouterr().out
    assert re.search(r"right tool\s+right device\s+median steps", out)
    assert re.search(r"all\s+15\s+13/15\s+13/15\s+1\b", out)
    assert re.search(rf"{TV}\s+2\s+2/2\s+0/2\s+2\b", out)
    assert re.search(rf"{SOUNDBAR}\s+2\s+0/2\s+2/2\s+0\b", out)


def test_without_a_subset_it_runs_every_reference_question(
    model: DeviceScriptedModel, tmp_path: Path
) -> None:
    assert main(["--out", str(tmp_path)]) == 0

    data = results(tmp_path)
    assert [q["id"] for q in data["questions"]] == [q.id for q in QUESTIONS]
    assert data["subset"] == "all"


def test_a_model_error_on_one_question_is_recorded_as_a_failure_and_the_run_goes_on(
    model: DeviceScriptedModel, tmp_path: Path
) -> None:
    model.fail_on = "epson-ecotank-et-2830-1"

    assert main(["--subset", "ci", "--out", str(tmp_path)]) == 0

    data = results(tmp_path)
    runs = {q["id"]: q for q in data["questions"]}
    failed = runs["epson-ecotank-et-2830-1"]
    assert (failed["right_tool"], failed["right_device"], failed["steps"]) == (False, False, None)
    assert "the model is down" in failed["error"]
    assert runs["epson-ecotank-et-2830-3"]["right_tool"] is True
    assert data["summary"]["errors"] == 1
    assert data["summary"]["right_tool"] == 12
