"""The HTTP API and its page, against a real Postgres with pgvector.

The app is the real one, called over HTTP; only the model calls (`llm.complete`, `llm.embed`) are
replaced. The last test starts it with uvicorn as a user does.
"""

import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
import uvicorn
from fastapi.testclient import TestClient
from playwright.sync_api import Browser, Page, expect, sync_playwright

from askmystuff import llm
from askmystuff.api import ASK_LIMIT, MAX_OUTPUT_TOKENS, create_app
from askmystuff.llm import Completion, LLMError

PRINTER_URL = "https://example.test/printer.pdf"
QUESTION = "Comment recharger l'encre ?"


def vec(*weights: float) -> list[float]:
    return [*weights, *([0.0] * (768 - len(weights)))]


def add_device(conn: psycopg.Connection, slug: str, label: str, model: str, pages: int) -> None:
    row = conn.execute(
        "INSERT INTO devices (slug, kind, brand, model, label) VALUES (%s, 'k', 'Epson', %s, %s)"
        " RETURNING id",
        (slug, model, label),
    ).fetchone()
    assert row is not None
    doc = conn.execute(
        "INSERT INTO documents (device_id, source_url, sha256, pages) VALUES (%s, %s, %s, %s)"
        " RETURNING id",
        (row[0], f"https://example.test/{slug}.pdf", slug.ljust(64, "0"), pages),
    ).fetchone()
    assert doc is not None
    for page in (1, 2):
        conn.execute(
            "INSERT INTO chunks (document_id, page, section, text, embedding)"
            " VALUES (%s, %s, 'Section', %s, %s::vector)",
            (doc[0], page, f"Page {page} de {slug}", str(vec(1.0, page)).replace(" ", "")),
        )


class FakeModel:
    def __init__(self) -> None:
        self.reply = "Ouvrez le capot [printer p.2]."
        self.caps: list[int | None] = []
        self.error: Exception | None = None

    def complete(
        self,
        system: str,
        prompt: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Completion:
        self.caps.append(max_output_tokens)
        if self.error:
            raise self.error
        return Completion(self.reply, 1200, 80, 0.0042, 0.2, "fake-model")

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        return [vec(1.0) for _ in texts]


@pytest.fixture
def model(migrated: str, monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    monkeypatch.setenv("DATABASE_URL", migrated)
    with psycopg.connect(migrated, autocommit=True) as conn:
        add_device(conn, "printer", "Imprimante", "ET-2830", 96)
        add_device(conn, "tv", "Téléviseur", "8501", 120)
    fake = FakeModel()
    monkeypatch.setattr(llm, "complete", fake.complete)
    monkeypatch.setattr(llm, "embed", fake.embed)
    return fake


@pytest.fixture
def client(model: FakeModel) -> Iterator[TestClient]:
    with TestClient(create_app()) as client:
        yield client


def ask(client: TestClient, device: str = "printer", question: str = QUESTION, **headers: str):
    return client.post("/ask", json={"device": device, "question": question}, headers=headers)


# --- criterion 1: /devices and /ask ---------------------------------------------------------------


def test_devices_lists_slug_label_brand_model_pages_and_the_manual_url(client: TestClient) -> None:
    response = client.get("/devices")

    assert response.status_code == 200
    assert response.json() == [
        {
            "slug": "printer",
            "label": "Imprimante",
            "brand": "Epson",
            "model": "ET-2830",
            "pages": 96,
            "url": "https://example.test/printer.pdf",
        },
        {
            "slug": "tv",
            "label": "Téléviseur",
            "brand": "Epson",
            "model": "8501",
            "pages": 120,
            "url": "https://example.test/tv.pdf",
        },
    ]


def test_ask_returns_the_answer_citations_timings_and_cost(
    client: TestClient, model: FakeModel
) -> None:
    response = ask(client)

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["text"] == model.reply
    assert body["citations"] == [{"device": "printer", "page": 2}]
    assert body["refused"] is False
    assert body["cost_usd"] == 0.0042
    assert body["model"] == "fake-model"
    assert (body["input_tokens"], body["output_tokens"]) == (1200, 80)
    assert set(body["timings"]) == {"embed_s", "search_s", "model_s", "total_s"}
    assert body["timings"]["total_s"] >= body["timings"]["model_s"] > 0


def test_ask_shows_a_refusal_as_refused_without_citations(
    client: TestClient, model: FakeModel
) -> None:
    model.reply = "NOT_FOUND"

    body = ask(client).json()

    assert (body["refused"], body["citations"]) == (True, [])


def test_ask_answers_from_the_selected_device_only(client: TestClient, model: FakeModel) -> None:
    model.reply = "Voir [tv p.1]."  # a page of the TV, while the printer is selected

    assert ask(client, "printer").json()["citations"] == []
    assert ask(client, "tv").json()["citations"] == [{"device": "tv", "page": 1}]


def test_ask_caps_the_output_tokens_of_the_answer(client: TestClient, model: FakeModel) -> None:
    ask(client)

    assert model.caps == [MAX_OUTPUT_TOKENS]


def test_ask_an_unknown_device_is_404(client: TestClient) -> None:
    assert ask(client, "toaster").status_code == 404


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_ask_an_empty_or_too_long_question_is_422(client: TestClient, question: str) -> None:
    assert ask(client, question=question).status_code == 422


def test_ask_a_question_of_500_characters_is_answered(client: TestClient) -> None:
    assert ask(client, question="x" * 500).status_code == 200


def test_ask_a_failing_model_is_a_502_not_a_crash(client: TestClient, model: FakeModel) -> None:
    model.error = LLMError("quota")

    assert ask(client).status_code == 502


# --- criterion 2 and 3 and 4: the page ------------------------------------------------------------


def test_the_page_is_one_self_contained_html_document(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    # No external script, style, font or CDN: the only absolute link is the repository's.
    assert not re.search(r"<script[^>]+src=|<link\b|@import|@font-face", html)
    assert set(re.findall(r"https?://[^\s\"'<>)]+", html)) <= {
        "https://github.com/edaubert42/askmystuff"
    }
    assert "prefers-color-scheme: dark" in html
    assert 'name="viewport"' in html
    assert "linear-gradient" in html


def test_the_page_has_the_chips_the_answer_card_the_badge_and_the_footer(
    client: TestClient,
) -> None:
    html = client.get("/").text

    for expected in (
        "/devices",  # the chips come from the API
        "/ask",
        "localStorage",  # the last device is remembered
        "#page=",  # a citation links to the manual's page
        '"_blank"',  # in a new tab
        "Not in the manual",
        "Loading",
        "Search ",
        "Answer ",
        "Answers are generated: check the manual.",
        'href="https://github.com/edaubert42/askmystuff"',
    ):
        assert expected in html or expected.replace('"', "'") in html, expected


# The page's script, run by a real browser against the real app served by uvicorn.


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as p:
        # The Chrome of the machine (GitHub runners have one), else `playwright install chromium`.
        chrome = shutil.which("google-chrome") or shutil.which("chromium")
        browser = p.chromium.launch(executable_path=chrome)
        yield browser
        browser.close()


@pytest.fixture
def page(model: FakeModel, browser: Browser) -> Iterator[Page]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.05)
    context = browser.new_context(base_url=f"http://127.0.0.1:{port}")
    page = context.new_page()
    page.goto("/")
    try:
        yield page
    finally:
        context.close()
        server.should_exit = True
        thread.join(timeout=10)


def submit(page: Page, question: str = QUESTION) -> None:
    page.fill("#question", question)
    page.press("#question", "Enter")


def test_the_page_shows_the_devices_as_chips_and_remembers_the_last_one(page: Page) -> None:
    chips = page.locator(".device")
    expect(chips).to_have_text(["Imprimante ET-2830", "Téléviseur 8501"])
    expect(chips.nth(0)).to_have_attribute("aria-pressed", "true")

    chips.nth(1).click()
    page.reload()

    expect(page.locator(".device").nth(1)).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".device").nth(0)).to_have_attribute("aria-pressed", "false")


def test_the_answer_card_links_each_citation_to_its_page_and_shows_the_badge(page: Page) -> None:
    submit(page)

    card = page.locator("#answer .card")
    expect(card.locator("p")).to_have_text("Ouvrez le capot.")
    cite = card.locator("a.cite")
    expect(cite).to_have_text("p. 2")
    expect(cite).to_have_attribute("href", "https://example.test/printer.pdf#page=2")
    expect(cite).to_have_attribute("target", "_blank")
    expect(card.locator(".badge")).to_have_text(
        re.compile(r"^Search \d+ ms · Answer \d+ ms · \$0\.004$")
    )


def test_a_refusal_is_shown_as_not_in_the_manual(page: Page, model: FakeModel) -> None:
    model.reply = "NOT_FOUND"

    submit(page)

    card = page.locator("#answer .card.refused")
    expect(card).to_contain_text("Not in the manual: Imprimante")
    expect(card.locator("a.cite")).to_have_count(0)


def test_the_page_shows_a_loading_state_while_waiting(
    page: Page, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()

    def slow(*args: Any, **kwargs: Any) -> Completion:
        release.wait(10)
        return model.complete(*args, **kwargs)

    monkeypatch.setattr(llm, "complete", slow)

    submit(page)

    expect(page.locator("#answer .card.loading")).to_be_visible()
    release.set()
    expect(page.locator("#answer .card .badge")).to_be_visible()


# --- criterion 5: the rate limit ------------------------------------------------------------------


def test_the_11th_question_in_an_hour_from_one_client_is_429(client: TestClient) -> None:
    assert ASK_LIMIT == 10
    statuses = [ask(client).status_code for _ in range(ASK_LIMIT + 1)]

    assert statuses == [200] * ASK_LIMIT + [429]


def test_the_limit_is_per_client_and_the_first_forwarded_address_is_the_client(
    client: TestClient,
) -> None:
    for _ in range(ASK_LIMIT):
        assert ask(client, **{"X-Forwarded-For": "1.1.1.1, 10.0.0.1"}).status_code == 200

    assert ask(client, **{"X-Forwarded-For": "1.1.1.1, 10.0.0.2"}).status_code == 429
    assert ask(client, **{"X-Forwarded-For": "2.2.2.2, 10.0.0.1"}).status_code == 200


def test_a_question_is_allowed_again_an_hour_later(model: FakeModel) -> None:
    now = [1000.0]
    with TestClient(create_app(clock=lambda: now[0])) as client:
        for _ in range(ASK_LIMIT):
            ask(client)
        assert ask(client).status_code == 429

        now[0] += 3601
        assert ask(client).status_code == 200


def test_a_refused_question_does_not_use_the_model_again(
    client: TestClient, model: FakeModel
) -> None:
    for _ in range(ASK_LIMIT + 1):
        ask(client)

    assert len(model.caps) == ASK_LIMIT


# --- criterion 6: /health -------------------------------------------------------------------------


def test_health_is_200_when_the_database_answers(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


def test_health_is_503_when_the_database_does_not_answer(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody:x@127.0.0.1:1/none?connect_timeout=1")

    assert client.get("/health").status_code == 503


# --- criterion 7: uvicorn -------------------------------------------------------------------------


def test_uvicorn_starts_the_app(migrated: str) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "DATABASE_URL": migrated}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "askmystuff.api:app", "--port", str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
                    assert reply.status == 200
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as reply:
                    assert b"<html" in reply.read()
                break
            except (urllib.error.URLError, ConnectionError):
                assert server.poll() is None and time.monotonic() < deadline, (
                    "uvicorn did not start"
                )
                time.sleep(0.2)
    finally:
        server.terminate()
        server.wait(timeout=10)
