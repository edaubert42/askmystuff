"""A failed model call: the API logs its reason, and the public answer stays the same.

The app is the real one, called over HTTP, against a real Postgres with pgvector; only the model
calls (`llm.complete`, `llm.embed`) are replaced.
"""

import logging
from collections.abc import Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient

from askmystuff import llm
from askmystuff.api import create_app
from askmystuff.llm import Completion, LLMError

SLUG = "epson-ecotank-et-2830"
PROVIDER_TEXT = "429 RESOURCE_EXHAUSTED: embedding quota exceeded"
VECTOR = str([1.0, *([0.0] * 767)]).replace(" ", "")


def refuse(*args: object, **kwargs: object) -> Completion:
    raise LLMError(PROVIDER_TEXT)


def embed(texts: list[str], task: str) -> list[list[float]]:
    return [[1.0, *([0.0] * 767)] for _ in texts]


@pytest.fixture
def client(migrated: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", migrated)
    with psycopg.connect(migrated, autocommit=True) as conn:
        device = conn.execute(
            "INSERT INTO devices (slug, kind, brand, model, label)"
            " VALUES (%s, 'k', 'Epson', 'ET-2830', 'Printer') RETURNING id",
            (SLUG,),
        ).fetchone()
        assert device is not None
        doc = conn.execute(
            "INSERT INTO documents (device_id, source_url, sha256, pages)"
            " VALUES (%s, 'https://example.test/a.pdf', %s, 1) RETURNING id",
            (device[0], "0" * 64),
        ).fetchone()
        assert doc is not None
        conn.execute(
            "INSERT INTO chunks (document_id, page, section, text, embedding)"
            " VALUES (%s, 1, 'Section', 'Page 1', %s::vector)",
            (doc[0], VECTOR),
        )
    monkeypatch.setattr(llm, "complete", refuse)
    monkeypatch.setattr(llm, "embed", embed)
    with TestClient(create_app()) as client:
        yield client


def ask(client: TestClient):
    return client.post("/ask", json={"device": SLUG, "question": "Comment recharger l'encre ?"})


def test_a_failed_model_call_logs_its_message_at_error_on_the_api_logger(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        ask(client)

    records = [r for r in caplog.records if r.name == "askmystuff.api"]
    assert [r.levelno for r in records] == [logging.ERROR]
    assert PROVIDER_TEXT in records[0].getMessage()


def test_a_failed_model_call_keeps_the_502_and_hides_the_provider_text(
    client: TestClient,
) -> None:
    response = ask(client)

    assert response.status_code == 502
    assert response.json() == {"detail": "the model could not answer, try again"}
    assert PROVIDER_TEXT not in response.text
