"""Answering a question from one device's manual, against a real Postgres with pgvector.

Only the model calls are replaced (`llm.embed`, `llm.complete`): the SQL, the hybrid search and the
prompt are real. Each test reads the prompt the fake model received.
"""

import logging
import re
import time

import psycopg
import pytest

from askmystuff import llm
from askmystuff.ask import Answer, Mode, Timings, ask
from askmystuff.ask.__main__ import main
from askmystuff.llm import Completion

EMBED_S = 0.05  # how long the fake embedding takes
MODEL_S = 0.15  # how long the fake completion takes: longer, so the two cannot be swapped
QUESTION = "Que veut dire E21 ?"


def vec(*weights: float) -> list[float]:
    return [*weights, *([0.0] * (768 - len(weights)))]


def add_manual(conn: psycopg.Connection, slug: str, pages: dict[int, str]) -> None:
    """One device, one document, one chunk per page; page N is at distance N from the question."""
    row = conn.execute(
        "INSERT INTO devices (slug, kind, brand, model, label) VALUES (%s, 'k', 'b', 'm', 'l')"
        " RETURNING id",
        (slug,),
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
            " VALUES (%s, %s, 'Section', %s, %s::vector)",
            (row[0], page, text, str(vec(1.0, page)).replace(" ", "")),
        )


class FakeModel:
    """Stands in for `llm.complete` and `llm.embed`: records the calls, replies `reply`."""

    def __init__(self) -> None:
        self.reply = "Rechargez [printer p.1]."
        self.prompts: list[tuple[str, str]] = []
        self.embedded: list[list[str]] = []
        self.caps: list[int | None] = []

    def complete(
        self,
        system: str,
        prompt: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Completion:
        time.sleep(MODEL_S)
        self.prompts.append((system, prompt))
        self.caps.append(max_output_tokens)
        return Completion(self.reply, 1200, 80, 0.0042, MODEL_S, "fake-model")

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        time.sleep(EMBED_S)
        self.embedded.append(texts)
        return [vec(1.0) for _ in texts]

    @property
    def pages(self) -> list[int]:
        """The pages of the excerpts in the last prompt, in prompt order."""
        return [int(p) for p in re.findall(r'<excerpt manual="printer" page="(\d+)"', self.prompt)]

    @property
    def prompt(self) -> str:
        return self.prompts[-1][1]


@pytest.fixture
def fake(migrated: str, monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    """A printer with 8 pages, inserted out of order, a TV that matches the questions, the fake."""
    monkeypatch.setenv("DATABASE_URL", migrated)
    with psycopg.connect(migrated, autocommit=True) as conn:
        add_manual(conn, "printer", {p: f"Page {p} imprimante" for p in (3, 1, 8, 2, 7, 4, 6, 5)})
        add_manual(conn, "tv", {1: "Erreur E21 du téléviseur", 2: "Page de la télé"})
    model = FakeModel()
    monkeypatch.setattr(llm, "complete", model.complete)
    monkeypatch.setattr(llm, "embed", model.embed)
    return model


# --- criterion 1: ask() and its two modes --------------------------------------------------------


def test_rag_mode_puts_the_5_best_chunks_in_the_prompt(fake: FakeModel) -> None:
    answer = ask("printer", QUESTION)

    assert fake.embedded == [[QUESTION]]
    assert fake.pages == [1, 2, 3, 4, 5]  # the 5 nearest, best first
    assert f"<question>\n{QUESTION}\n</question>" in fake.prompt
    assert isinstance(answer, Answer)
    assert (answer.text, answer.citations, answer.refused) == (fake.reply, [("printer", 1)], False)
    assert answer.completion == Completion(fake.reply, 1200, 80, 0.0042, MODEL_S, "fake-model")


def test_full_mode_puts_every_chunk_in_page_order_without_retrieval(fake: FakeModel) -> None:
    ask("printer", QUESTION, mode="full")

    assert fake.embedded == []
    assert fake.pages == [1, 2, 3, 4, 5, 6, 7, 8]
    assert "Page 8 imprimante" in fake.prompt


def test_the_output_cap_reaches_the_model(fake: FakeModel) -> None:
    ask("printer", QUESTION)
    ask("printer", QUESTION, max_output_tokens=400)

    assert fake.caps == [None, 400]


# --- criterion 2: the system prompt ---------------------------------------------------------------


def test_the_system_prompt_sets_the_rules(fake: FakeModel) -> None:
    ask("printer", QUESTION)

    system = fake.prompts[0][0]
    assert "only from the excerpts" in system
    assert "[printer p.N]" in system
    assert "language of the question" in system
    assert "reply exactly NOT_FOUND" in system


def test_the_language_of_the_answer_is_said_again_after_the_question(fake: FakeModel) -> None:
    """Said in the system prompt only, Gemini answered 5 English questions of 6 in French."""
    ask("printer", QUESTION)

    after = fake.prompt.split("</question>")[1]
    assert (
        after.strip()
        == "Answer in the language of the question, not in the language of the excerpts."
    )


# --- criterion 3: citations -----------------------------------------------------------------------


def test_citations_are_parsed_from_the_text_in_order_once_each(fake: FakeModel) -> None:
    fake.reply = (
        "Ouvrez [printer p.3]. Puis [printer p.1] [printer p.3]; [printer p.2, printer p.4]."
    )

    assert ask("printer", QUESTION).citations == [("printer", p) for p in (3, 1, 2, 4)]


def test_a_cited_page_not_in_the_excerpts_is_dropped_and_logged(
    fake: FakeModel, caplog: pytest.LogCaptureFixture
) -> None:
    # Pages 1 to 5 are the excerpts: page 8 exists in the manual but was not given to the model.
    fake.reply = "Voir [printer p.2], [printer p.8] et [tv p.1]."

    with caplog.at_level(logging.WARNING, logger="askmystuff.ask"):
        answer = ask("printer", QUESTION)

    assert answer.citations == [("printer", 2)]
    assert "[printer p.8]" in caplog.text
    assert "[tv p.1]" in caplog.text
    assert "[printer p.2]" not in caplog.text


# --- criterion 4: the command line ----------------------------------------------------------------


@pytest.mark.parametrize("full", [False, True])
def test_the_command_prints_the_answer_citations_tokens_cost_and_timings(
    fake: FakeModel, capsys: pytest.CaptureFixture[str], full: bool
) -> None:
    code = main([QUESTION, "--device", "printer", *(["--mode", "full"] * full)])

    out = capsys.readouterr().out
    assert code == 0
    assert "Rechargez [printer p.1]." in out
    assert "citations: [printer p.1]" in out
    assert "tokens: 1200 in, 80 out" in out
    assert "cost: $0.0042" in out
    found = re.search(r"timings: embed (\S+)s, search (\S+)s, model (\S+)s, total (\S+)s", out)
    assert found is not None
    embed_s, search_s, model_s, total_s = map(float, found.groups())
    assert (embed_s == 0, search_s == 0) == (full, full)
    assert MODEL_S - 0.01 <= model_s <= total_s


def test_the_command_fails_with_a_message_for_a_device_without_chunks(
    fake: FakeModel, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([QUESTION, "--device", "nope"]) == 1
    assert "no chunk of device 'nope'" in capsys.readouterr().err


# --- criterion 5: timings -------------------------------------------------------------------------


def test_rag_timings_hold_embedding_search_model_and_total_seconds(fake: FakeModel) -> None:
    t = ask("printer", QUESTION).timings

    assert isinstance(t, Timings)
    assert EMBED_S <= t.embed_s < MODEL_S  # the fake embedding only
    assert t.search_s > 0
    assert MODEL_S <= t.model_s < MODEL_S + EMBED_S
    assert t.total_s >= t.embed_s + t.search_s + t.model_s


def test_full_timings_have_no_embedding_and_no_search(fake: FakeModel) -> None:
    t = ask("printer", QUESTION, mode="full").timings

    assert (t.embed_s, t.search_s) == (0, 0)
    assert MODEL_S <= t.model_s <= t.total_s


# --- criterion 6: only the selected device, NOT_FOUND ---------------------------------------------


@pytest.mark.parametrize("mode", ["rag", "full"])
def test_the_prompt_holds_only_the_selected_devices_excerpts(fake: FakeModel, mode: Mode) -> None:
    ask("printer", "Erreur E21 du téléviseur", mode=mode)

    assert "imprimante" in fake.prompt
    assert "télé" not in fake.prompt.split("<question>")[0]
    assert fake.prompt.count('manual="printer"') == len(fake.pages) > 0
    assert 'manual="tv"' not in fake.prompt


@pytest.mark.parametrize("reply", ["NOT_FOUND", "  NOT_FOUND\n", "NOT_FOUND."])
def test_not_found_is_a_refusal_without_citations(fake: FakeModel, reply: str) -> None:
    fake.reply = reply

    answer = ask("printer", "Quelle est la capitale du Pérou ?")

    assert (answer.refused, answer.citations) == (True, [])


def test_an_answer_that_mentions_not_found_is_not_a_refusal(fake: FakeModel) -> None:
    fake.reply = "Le code NOT_FOUND n'existe pas ; E21 : bourrage [printer p.2]."

    answer = ask("printer", QUESTION)

    assert (answer.refused, answer.citations) == (False, [("printer", 2)])


def test_the_command_says_when_the_manual_does_not_answer(
    fake: FakeModel, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.reply = "NOT_FOUND"

    assert main(["Quelle est la capitale du Pérou ?", "--device", "printer"]) == 0
    assert "Not found in the manual." in capsys.readouterr().out
