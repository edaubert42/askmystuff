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
from askmystuff.ask import Answer, AskError, Mode, Timings, ask
from askmystuff.ask.__main__ import main
from askmystuff.llm import Completion

EMBED_S = 0.05  # how long the fake embedding takes
MODEL_S = 0.15  # how long the fake completion takes: longer, so the two cannot be swapped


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
        vector = "[" + ",".join(str(x) for x in vec(1.0, page)) + "]"
        conn.execute(
            "INSERT INTO chunks (document_id, page, section, text, embedding)"
            " VALUES (%s, %s, 'Section', %s, %s::vector)",
            (row[0], page, text, vector),
        )


class FakeModel:
    """Stands in for `llm.complete` and `llm.embed`: records the calls, replies `reply`."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []
        self.embedded: list[list[str]] = []

    def complete(self, system: str, prompt: str, model: str | None = None) -> Completion:
        time.sleep(MODEL_S)
        self.prompts.append((system, prompt))
        return Completion(self.reply, 1200, 80, 0.0042, MODEL_S, "fake-model")

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        time.sleep(EMBED_S)
        self.embedded.append(texts)
        return [vec(1.0) for _ in texts]

    @property
    def pages(self) -> list[int]:
        """The pages of the excerpts in the last prompt, in prompt order."""
        return [
            int(p) for p in re.findall(r'<excerpt manual="[^"]+" page="(\d+)"', self.prompts[-1][1])
        ]


@pytest.fixture
def manuals(migrated: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """A printer with 8 pages, inserted out of order, and a TV whose text matches every question."""
    monkeypatch.setenv("DATABASE_URL", migrated)
    with psycopg.connect(migrated, autocommit=True) as conn:
        add_manual(
            conn, "printer", {p: f"Page {p} de l'imprimante" for p in (3, 1, 8, 2, 7, 4, 6, 5)}
        )
        add_manual(conn, "tv", {1: "Erreur E21 du téléviseur", 2: "Page de la télé"})
    return migrated


def model(monkeypatch: pytest.MonkeyPatch, reply: str = "Rechargez [printer p.1].") -> FakeModel:
    fake = FakeModel(reply)
    monkeypatch.setattr(llm, "complete", fake.complete)
    monkeypatch.setattr(llm, "embed", fake.embed)
    return fake


# --- criterion 1: ask() and its two modes --------------------------------------------------------


def test_rag_mode_puts_the_5_best_chunks_in_the_prompt(
    manuals: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = model(monkeypatch)

    answer = ask("printer", "Que veut dire E21 ?")

    assert fake.embedded == [["Que veut dire E21 ?"]]
    assert fake.pages == [1, 2, 3, 4, 5]  # the 5 nearest, best first
    assert "Que veut dire E21 ?" in fake.prompts[0][1]
    assert isinstance(answer, Answer)
    assert answer.text == "Rechargez [printer p.1]."
    assert answer.citations == [("printer", 1)]
    assert answer.refused is False
    assert answer.completion == Completion(
        "Rechargez [printer p.1].", 1200, 80, 0.0042, MODEL_S, "fake-model"
    )


def test_full_mode_puts_every_chunk_in_page_order_without_retrieval(
    manuals: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = model(monkeypatch)

    ask("printer", "Que veut dire E21 ?", mode="full")

    assert fake.embedded == []
    assert fake.pages == [1, 2, 3, 4, 5, 6, 7, 8]
    assert "Page 8 de l'imprimante" in fake.prompts[0][1]


def test_a_device_without_chunks_is_an_error(manuals: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model(monkeypatch)

    with pytest.raises(AskError, match="unknown-device"):
        ask("unknown-device", "Que veut dire E21 ?", mode="full")


# --- criterion 2: the system prompt ---------------------------------------------------------------


def test_the_system_prompt_sets_the_rules(manuals: str, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = model(monkeypatch)

    ask("printer", "Que veut dire E21 ?")

    system = fake.prompts[0][0]
    assert "only from the excerpts" in system
    assert "[printer p.N]" in system
    assert "language of the question" in system
    assert "reply exactly NOT_FOUND" in system


# --- criterion 3: citations -----------------------------------------------------------------------


def test_citations_are_parsed_from_the_text_in_order_once_each(
    manuals: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model(
        monkeypatch,
        "Ouvrez [printer p.3]. Puis [printer p.1] [printer p.3]; [printer p.2, printer p.4].",
    )

    assert ask("printer", "Comment ?").citations == [
        ("printer", 3),
        ("printer", 1),
        ("printer", 2),
        ("printer", 4),
    ]


def test_a_cited_page_not_in_the_excerpts_is_dropped_and_logged(
    manuals: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Pages 1 to 5 are the excerpts: page 8 exists in the manual but was not given to the model.
    model(monkeypatch, "Voir [printer p.2], [printer p.8] et [tv p.1].")

    with caplog.at_level(logging.WARNING, logger="askmystuff.ask"):
        answer = ask("printer", "Que veut dire E21 ?")

    assert answer.citations == [("printer", 2)]
    assert "[printer p.8]" in caplog.text
    assert "[tv p.1]" in caplog.text
    assert "[printer p.2]" not in caplog.text


# --- criterion 4: the command line ----------------------------------------------------------------


@pytest.mark.parametrize("full", [False, True])
def test_the_command_prints_the_answer_citations_tokens_cost_and_timings(
    manuals: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], full: bool
) -> None:
    model(monkeypatch, "Rechargez [printer p.1].")

    code = main(["Que veut dire E21 ?", "--device", "printer", *(["--mode", "full"] * full)])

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
    manuals: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model(monkeypatch)

    assert main(["Que veut dire E21 ?", "--device", "nope"]) == 1
    assert "nope" in capsys.readouterr().err


# --- criterion 5: timings -------------------------------------------------------------------------


def test_rag_timings_hold_embedding_search_model_and_total_seconds(
    manuals: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model(monkeypatch)

    t = ask("printer", "Que veut dire E21 ?").timings

    assert isinstance(t, Timings)
    assert EMBED_S <= t.embed_s < MODEL_S  # the fake embedding only
    assert t.search_s > 0
    assert MODEL_S <= t.model_s < MODEL_S + EMBED_S
    assert t.total_s >= t.embed_s + t.search_s + t.model_s


def test_full_timings_have_no_embedding_and_no_search(
    manuals: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model(monkeypatch)

    t = ask("printer", "Que veut dire E21 ?", mode="full").timings

    assert (t.embed_s, t.search_s) == (0, 0)
    assert MODEL_S <= t.model_s <= t.total_s


# --- criterion 6: only the selected device, NOT_FOUND ---------------------------------------------


@pytest.mark.parametrize("mode", ["rag", "full"])
def test_the_prompt_holds_only_the_selected_devices_excerpts(
    manuals: str, monkeypatch: pytest.MonkeyPatch, mode: Mode
) -> None:
    fake = model(monkeypatch)

    ask("printer", "Erreur E21 du téléviseur", mode=mode)

    prompt = fake.prompts[0][1]
    assert "imprimante" in prompt
    assert "Page de la télé" not in prompt
    assert prompt.count('manual="printer"') == len(fake.pages)
    assert 'manual="tv"' not in prompt


@pytest.mark.parametrize("reply", ["NOT_FOUND", "  NOT_FOUND\n", "NOT_FOUND."])
def test_not_found_is_a_refusal_without_citations(
    manuals: str, monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    model(monkeypatch, reply)

    answer = ask("printer", "Quelle est la capitale du Pérou ?")

    assert answer.refused is True
    assert answer.citations == []


def test_an_answer_that_mentions_not_found_is_not_a_refusal(
    manuals: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model(monkeypatch, "Le code NOT_FOUND n'existe pas ; E21 : bourrage [printer p.2].")

    answer = ask("printer", "Que veut dire E21 ?")

    assert answer.refused is False
    assert answer.citations == [("printer", 2)]


def test_the_command_says_when_the_manual_does_not_answer(
    manuals: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model(monkeypatch, "NOT_FOUND")

    assert main(["Quelle est la capitale du Pérou ?", "--device", "printer"]) == 0
    assert "Not found in the manual." in capsys.readouterr().out
