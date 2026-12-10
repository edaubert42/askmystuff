"""The agent's tool loop, against a real Postgres with pgvector.

Only the model calls are replaced: `llm.complete` replies from a script and `llm.embed` returns a
fixed vector. The tools, the SQL and the hybrid search are real; each test reads the prompts.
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

# One device, one document and one chunk per page; page N is at distance N from the question.
MANUAL_SQL = """
WITH v AS (INSERT INTO devices (slug, kind, brand, model, label)
           VALUES (%(slug)s, 'k', 'b', 'm', 'l') RETURNING id),
     d AS (INSERT INTO documents (device_id, source_url, sha256, pages)
           SELECT id, 'u', %(slug)s, 99 FROM v RETURNING id)
INSERT INTO chunks (document_id, page, section, text, embedding)
SELECT d.id, p, 'Dépannage', t, ('[1,' || p || repeat(',0', 766) || ']')::vector
FROM d, unnest(%(pages)s::int[], %(texts)s::text[]) AS u(p, t)
"""


def call(tool: str, **arguments: Any) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


def results(prompt: str) -> list[str]:
    """The tool results the prompt holds, in order."""
    return re.findall(r'<tool_result n="\d+">\n(.*?)\n</tool_result>', prompt, re.DOTALL)


class ScriptedModel:
    """Stands in for `llm.complete`: replies the script in order, then its last reply forever."""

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


def fake_embed(texts: list[str], task: str) -> list[list[float]]:
    return [[1.0, *([0.0] * 767)] for _ in texts]


@pytest.fixture
def model(migrated: str, monkeypatch: pytest.MonkeyPatch) -> ScriptedModel:
    """A printer with 8 pages, inserted out of order, a TV whose page matches the queries."""
    monkeypatch.setenv("DATABASE_URL", migrated)
    printer = [3, 1, 8, 2, 7, 4, 6, 5]
    with psycopg.connect(migrated, autocommit=True) as conn:
        texts = [f"Page {p} imprimante" for p in printer]
        conn.execute(MANUAL_SQL, {"slug": PRINTER, "pages": printer, "texts": texts})
        tv = ["Erreur E-01 du téléviseur"]
        conn.execute(MANUAL_SQL, {"slug": "philips-tv-8501", "pages": [1], "texts": tv})
    scripted = ScriptedModel()
    monkeypatch.setattr(llm, "complete", scripted.complete)
    monkeypatch.setattr(llm, "embed", fake_embed)
    return scripted


# --- criteria 1, 2 and 5: run_agent(), the two tools, the JSON tool calls, a two-step search -----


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
    assert (answer.text, answer.refused) == (model.script[2], False)
    assert answer.citations == [(PRINTER, 2)]  # page 8 was not among the 5 passages returned
    assert f"[{PRINTER} p.8]" in caplog.text
    assert all(isinstance(s, Step) for s in answer.steps)
    assert [(s.tool, s.arguments, s.error) for s in answer.steps] == [
        ("list_devices", {}, None),
        ("search_manual", {"device": PRINTER, "query": "erreur E-01"}, None),
    ]
    assert len(model.calls) == 3
    assert QUESTION in model.prompts[0]
    # Each result reaches the next prompts, and its size is recorded.
    assert [len(r) for r in results(model.prompts[1])] == [answer.steps[0].result_chars]
    assert [len(r) for r in results(model.prompts[2])] == [s.result_chars for s in answer.steps]
    devices, passages = map(json.loads, results(model.prompts[2]))
    assert {d["slug"] for d in devices} == {PRINTER, "philips-tv-8501"}
    assert [(p["device"], p["page"]) for p in passages] == [(PRINTER, p) for p in range(1, 6)]
    assert "téléviseur" not in model.prompts[2]


def test_the_system_prompt_documents_the_json_calls_which_may_come_in_a_code_fence(
    model: ScriptedModel,
) -> None:
    model.script = [f"Je cherche.\n```json\n{call('list_devices')}\n```", "NOT_FOUND"]

    answer = run_agent(QUESTION)

    system = model.calls[0][0]
    assert '{"tool": "search_manual", "arguments": {"device":' in system
    assert "[slug p.N]" in system and "reply exactly NOT_FOUND" in system
    assert f"at most {MAX_TOOL_CALLS} tool calls" in system
    assert [s.tool for s in answer.steps] == ["list_devices"]
    assert PRINTER in results(model.prompts[1])[0]


# --- criteria 3 and 5: errors returned to the model, the step cap --------------------------------


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (call("reboot_printer"), "unknown tool 'reboot_printer'"),
        (call("search_manual", device=PRINTER), "search_manual takes device, query"),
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


@pytest.mark.parametrize(
    ("last", "refused", "citations"),
    [
        (call("list_devices"), True, []),  # still calls a tool: refuses
        (f"Rallumez [{PRINTER} p.1].", False, [(PRINTER, 1)]),  # answers with what it has
    ],
)
def test_after_the_last_tool_call_it_answers_or_refuses(
    model: ScriptedModel, last: str, refused: bool, citations: list[tuple[str, int]]
) -> None:
    model.script = [call("search_manual", device=PRINTER, query="E-01")] * MAX_TOOL_CALLS + [last]

    answer = run_agent(QUESTION)

    assert len(answer.steps) == MAX_TOOL_CALLS == 6
    assert len(model.calls) == MAX_TOOL_CALLS + 1
    assert "no tool calls left" in model.prompts[-1]
    assert all("no tool calls left" not in p for p in model.prompts[:-1])
    assert (answer.refused, answer.citations) == (refused, citations)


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
    assert re.search(r"1\. list_devices\(\) -> \d+ chars", out)
    assert re.search(rf'2\. search_manual\(device="{PRINTER}", query="E-01"\) -> \d+ chars', out)


# --- issue 35: memory of the devices the user owns -----------------------------------------------

TV = "philips-tv-8501"


def owned(url: str) -> list[tuple[str, str]]:
    """The rows of `user_devices`, as (user_id, device slug)."""
    with psycopg.connect(url) as conn:
        query = "SELECT user_id, slug FROM user_devices JOIN devices ON devices.id = device_id"
        return sorted(conn.execute(query + " ORDER BY 1, 2").fetchall())


def test_a_device_remembered_in_one_run_is_given_to_the_agent_in_the_next(
    model: ScriptedModel, migrated: str
) -> None:
    model.script = [call("remember_device", device=PRINTER), "Noté."]
    first = run_agent("J'ai une imprimante Epson.", user="alice")
    assert [(s.tool, s.error) for s in first.steps] == [("remember_device", None)]
    assert owned(migrated) == [("alice", PRINTER)]
    assert PRINTER in results(model.prompts[1])[0]
    assert PRINTER not in "\n".join(model.calls[0])  # alice owned nothing at the first start

    model.calls.clear()
    model.script = [call("my_devices"), "Vous avez une imprimante."]
    second = run_agent("Quels appareils ai-je ?", user="alice")

    assert PRINTER in "\n".join(model.calls[0])  # given at the start of the run
    assert [(s.tool, s.error) for s in second.steps] == [("my_devices", None)]
    assert [d["slug"] for d in json.loads(results(model.prompts[1])[0])] == [PRINTER]


def test_another_user_does_not_see_the_devices_of_alice(
    model: ScriptedModel, migrated: str
) -> None:
    model.script = [call("remember_device", device=PRINTER), "Noté."]
    run_agent("J'ai une imprimante Epson.", user="alice")
    model.calls.clear()
    model.script = [
        call("my_devices"),
        call("remember_device", device=TV),
        call("my_devices"),
        "Ok",
    ]

    run_agent("Quels appareils ai-je ?", user="bob")

    assert PRINTER not in "\n".join(model.calls[0])
    shown = [[d["slug"] for d in json.loads(r)] for r in results(model.prompts[3])]
    assert shown == [[], [TV], [TV]]
    assert owned(migrated) == [("alice", PRINTER), ("bob", TV)]


def test_remembering_a_device_twice_keeps_one_row_and_an_unknown_device_is_an_error(
    model: ScriptedModel, migrated: str
) -> None:
    model.script = [
        call("remember_device", device=PRINTER),
        call("remember_device", device=PRINTER),
        call("remember_device", device="fridge"),
        "Ok",
    ]

    answer = run_agent(QUESTION, user="alice")

    assert [s.error is None for s in answer.steps] == [True, True, False]
    assert "unknown device 'fridge'" in results(model.prompts[3])[2]
    assert owned(migrated) == [("alice", PRINTER)]


def test_without_a_user_the_memory_tools_are_not_offered_and_fail(model: ScriptedModel) -> None:
    model.script = [call("my_devices"), "NOT_FOUND"]

    answer = run_agent(QUESTION)

    assert "remember_device" not in model.calls[0][0]
    assert answer.steps[0].error is not None and "no user" in answer.steps[0].error


def test_the_command_takes_a_user_and_remembers_for_it(
    model: ScriptedModel, migrated: str, capsys: pytest.CaptureFixture[str]
) -> None:
    model.script = [call("remember_device", device=PRINTER), "Noté."]

    assert main(["J'ai une imprimante Epson.", "--user", "alice"]) == 0

    assert "remember_device" in capsys.readouterr().out
    assert owned(migrated) == [("alice", PRINTER)]
