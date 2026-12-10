"""The agent's tool loop, against a real Postgres with pgvector.

Only the model calls are replaced: `llm.complete` replies from a script, one reply per call, and
`llm.embed` returns a fixed vector. The tools, the SQL and the hybrid search are real; each test
reads the prompts the scripted model received.
"""

import json
import logging
import re
from typing import Any

import psycopg
import pytest

from askmystuff import llm
from askmystuff.agent import MAX_TOOL_CALLS, AgentAnswer, Step, run_agent
from askmystuff.agent.__main__ import main
from askmystuff.llm import Completion

QUESTION = "Mon imprimante affiche E-01, que faire ?"
PRINTER = "epson-ecotank-et-2830"


def vec(*weights: float) -> list[float]:
    return [*weights, *([0.0] * (768 - len(weights)))]


def add_manual(conn: psycopg.Connection, slug: str, label: str, pages: dict[int, str]) -> None:
    """One device, one document, one chunk per page; page N is at distance N from the question."""
    row = conn.execute(
        "INSERT INTO devices (slug, kind, brand, model, label) VALUES (%s, 'k', 'b', 'm', %s)"
        " RETURNING id",
        (slug, label),
    ).fetchone()
    assert row is not None
    row = conn.execute(
        "INSERT INTO documents (device_id, source_url, sha256, pages) VALUES (%s, 'u', %s, 99)"
        " RETURNING id",
        (row[0], slug.ljust(64, "0")),
    ).fetchone()
    assert row is not None
    for page, text in pages.items():
        conn.execute(
            "INSERT INTO chunks (document_id, page, section, text, embedding)"
            " VALUES (%s, %s, 'Dépannage', %s, %s::vector)",
            (row[0], page, text, str(vec(1.0, page)).replace(" ", "")),
        )


def call(tool: str, **arguments: Any) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


def results(prompt: str) -> list[str]:
    """The tool results the prompt holds, in order."""
    return re.findall(r'<tool_result n="\d+">\n(.*?)\n</tool_result>', prompt, re.DOTALL)


class ScriptedModel:
    """Stands in for `llm.complete`: replies the script in order, records every prompt."""

    def __init__(self) -> None:
        self.script: list[str] = []
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str, model: str | None = None) -> Completion:
        self.calls.append((system, prompt))
        reply = self.script[min(len(self.calls), len(self.script)) - 1]
        return Completion(reply, 900, 40, 0.001, 0.0, "fake-model")

    @property
    def prompts(self) -> list[str]:
        return [prompt for _, prompt in self.calls]


@pytest.fixture
def model(migrated: str, monkeypatch: pytest.MonkeyPatch) -> ScriptedModel:
    """A printer with 8 pages, a TV that also has an E-01 page, and the scripted model."""
    monkeypatch.setenv("DATABASE_URL", migrated)
    with psycopg.connect(migrated, autocommit=True) as conn:
        add_manual(
            conn,
            PRINTER,
            "Printer",
            {p: f"Page {p} : erreur E-01 imprimante" for p in (3, 1, 8, 2, 7, 4, 6, 5)},
        )
        add_manual(conn, "philips-tv-8501", "TV", {1: "Erreur E-01 du téléviseur"})
    scripted = ScriptedModel()
    monkeypatch.setattr(llm, "complete", scripted.complete)
    monkeypatch.setattr(llm, "embed", lambda texts, task: [vec(1.0) for _ in texts])
    return scripted


# --- criteria 1 and 2: run_agent(), the two tools, the JSON tool calls ---------------------------


def test_a_two_step_search_answers_with_citations_and_records_each_step(
    model: ScriptedModel, caplog: pytest.LogCaptureFixture
) -> None:
    model.script = [
        call("list_devices"),
        call("search_manual", device=PRINTER, query="erreur E-01"),
        f"Éteignez puis rallumez [{PRINTER} p.2]. Voir aussi [{PRINTER} p.8].",
    ]

    with caplog.at_level(logging.WARNING, logger="askmystuff.agent"):
        answer = run_agent(QUESTION)

    assert isinstance(answer, AgentAnswer)
    assert answer.text == model.script[2]
    assert answer.citations == [(PRINTER, 2)]  # page 8 was not among the 5 passages returned
    assert f"[{PRINTER} p.8]" in caplog.text
    assert answer.refused is False
    assert [(s.tool, s.arguments, s.error) for s in answer.steps] == [
        ("list_devices", {}, None),
        ("search_manual", {"device": PRINTER, "query": "erreur E-01"}, None),
    ]
    assert len(model.calls) == 3
    assert QUESTION in model.prompts[0]
    # Each result reaches the next prompt, and its size is recorded.
    assert [len(r) for r in results(model.prompts[1])] == [answer.steps[0].result_chars]
    assert [len(r) for r in results(model.prompts[2])] == [s.result_chars for s in answer.steps]
    devices, passages = results(model.prompts[2])
    assert {d["slug"] for d in json.loads(devices)} == {PRINTER, "philips-tv-8501"}
    assert "Page 2 : erreur E-01 imprimante" in passages


def test_search_manual_returns_the_5_best_passages_of_that_device_only(
    model: ScriptedModel,
) -> None:
    model.script = [call("search_manual", device=PRINTER, query="erreur E-01"), "NOT_FOUND"]

    run_agent(QUESTION)

    passages = json.loads(results(model.prompts[1])[0])
    assert [p["page"] for p in passages] == [1, 2, 3, 4, 5]
    assert {p["device"] for p in passages} == {PRINTER}
    assert "téléviseur" not in model.prompts[1]


def test_the_system_prompt_documents_the_json_tool_calls_and_the_answer_rules(
    model: ScriptedModel,
) -> None:
    model.script = ["NOT_FOUND"]

    run_agent(QUESTION)

    system = model.calls[0][0]
    assert '{"tool": "search_manual", "arguments": {"device":' in system
    assert "list_devices" in system
    assert "[slug p.N]" in system
    assert "reply exactly NOT_FOUND" in system
    assert f"at most {MAX_TOOL_CALLS} tool calls" in system


def test_a_tool_call_in_a_json_code_fence_is_parsed(model: ScriptedModel) -> None:
    model.script = [f"```json\n{call('list_devices')}\n```", "NOT_FOUND"]

    answer = run_agent(QUESTION)

    assert [s.tool for s in answer.steps] == ["list_devices"]
    assert PRINTER in model.prompts[1]


# --- criterion 3: the step cap, errors returned to the model -------------------------------------


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (call("reboot_printer"), "unknown tool 'reboot_printer'"),
        (call("search_manual", device=PRINTER), "query"),
        (call("search_manual", device="fridge", query="E-01"), "unknown device 'fridge'"),
        (call("list_devices", device=PRINTER), "takes no arguments"),
        ('{"tool": "search_manual", "arguments": {"device": ', "not valid JSON"),
    ],
)
def test_an_unknown_tool_or_bad_arguments_go_back_to_the_model_as_an_error(
    model: ScriptedModel, reply: str, error: str
) -> None:
    model.script = [reply, "NOT_FOUND"]

    answer = run_agent(QUESTION)

    assert len(answer.steps) == 1
    assert answer.steps[0].error is not None and error in answer.steps[0].error
    assert error in results(model.prompts[1])[0]
    assert answer.refused is True


def test_after_the_last_tool_call_it_must_answer_and_refuses_if_it_calls_again(
    model: ScriptedModel,
) -> None:
    model.script = [call("search_manual", device=PRINTER, query="E-01")]  # forever

    answer = run_agent(QUESTION)

    assert len(answer.steps) == MAX_TOOL_CALLS == 6
    assert len(model.calls) == MAX_TOOL_CALLS + 1
    assert "no tool calls left" in model.prompts[-1]
    assert all("no tool calls left" not in p for p in model.prompts[:-1])
    assert (answer.refused, answer.citations) == (True, [])


def test_after_the_last_tool_call_it_answers_with_what_it_has(model: ScriptedModel) -> None:
    model.script = [call("search_manual", device=PRINTER, query="E-01")] * MAX_TOOL_CALLS + [
        f"Rallumez l'imprimante [{PRINTER} p.1]."
    ]

    answer = run_agent(QUESTION)

    assert len(answer.steps) == MAX_TOOL_CALLS
    assert (answer.refused, answer.citations) == (False, [(PRINTER, 1)])


# --- criterion 5: a refusal ----------------------------------------------------------------------


def test_not_found_after_a_search_is_a_refusal_without_citations(model: ScriptedModel) -> None:
    model.script = [call("search_manual", device=PRINTER, query="capitale du Pérou"), "NOT_FOUND."]

    answer = run_agent("Quelle est la capitale du Pérou ?")

    assert (answer.refused, answer.citations, len(answer.steps)) == (True, [], 1)


# --- criterion 4: the command line ---------------------------------------------------------------


def test_the_command_prints_the_answer_and_the_steps(
    model: ScriptedModel, capsys: pytest.CaptureFixture[str]
) -> None:
    model.script = [
        call("list_devices"),
        call("search_manual", device=PRINTER, query="E-01"),
        f"Rallumez l'imprimante [{PRINTER} p.1].",
    ]

    assert main([QUESTION]) == 0

    out = capsys.readouterr().out
    assert f"Rallumez l'imprimante [{PRINTER} p.1]." in out
    assert f"citations: [{PRINTER} p.1]" in out
    assert "1. list_devices()" in out
    assert f'2. search_manual(device="{PRINTER}", query="E-01")' in out
    assert "chars" in out


def test_the_command_says_when_the_manuals_do_not_answer(
    model: ScriptedModel, capsys: pytest.CaptureFixture[str]
) -> None:
    model.script = ["NOT_FOUND"]

    assert main(["Quelle est la capitale du Pérou ?"]) == 0
    assert "Not found in the manuals." in capsys.readouterr().out
