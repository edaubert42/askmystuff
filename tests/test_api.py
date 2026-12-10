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
from collections.abc import Callable, Iterator
from typing import Any

import psycopg
import pytest
import uvicorn
from fastapi.testclient import TestClient
from playwright.sync_api import Browser, BrowserContext, Page, Request, expect, sync_playwright

from askmystuff import llm
from askmystuff.api import ASK_LIMIT, MAX_OUTPUT_TOKENS, create_app
from askmystuff.ask import detect_prompt
from askmystuff.llm import Completion, LLMError

PRINTER = "epson-ecotank-et-2830"  # real slugs: the page names and draws a device by its slug
TV = "philips-tv-8501"
GADGET = "unknown-gadget"
APOS = chr(0x2019)  # the French typographic apostrophe of the page's texts
QUESTION = "Comment recharger l'encre ?"
DETECT_COST = 0.0008
DETECT_S = 0.05  # how long the fake detection takes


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
        self.reply = f"Ouvrez le capot [{PRINTER} p.2]. Puis fermez-le [{PRINTER} p.1]."
        self.caps: list[int | None] = []  # one per answering call
        self.detection = PRINTER  # what the detection call replies
        self.detections = 0  # detection calls: those that get the detection prompt
        self.error: Exception | None = None

    def complete(
        self,
        system: str,
        prompt: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Completion:
        if self.error:
            raise self.error
        if system == detect_prompt.SYSTEM:
            self.detections += 1
            time.sleep(DETECT_S)
            return Completion(self.detection, 300, 4, DETECT_COST, DETECT_S, "fake-detect")
        self.caps.append(max_output_tokens)
        return Completion(self.reply, 1200, 80, 0.0042, 0.2, "fake-model")

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        return [vec(1.0) for _ in texts]


@pytest.fixture
def model(migrated: str, monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    monkeypatch.setenv("DATABASE_URL", migrated)
    with psycopg.connect(migrated, autocommit=True) as conn:
        add_device(conn, PRINTER, "Printer", "ET-2830", 96)
        add_device(conn, TV, "TV", "8501", 120)
        add_device(conn, GADGET, "Gadget", "G1", 10)
    fake = FakeModel()
    monkeypatch.setattr(llm, "complete", fake.complete)
    monkeypatch.setattr(llm, "embed", fake.embed)
    return fake


@pytest.fixture
def client(model: FakeModel) -> Iterator[TestClient]:
    with TestClient(create_app()) as client:
        yield client


def ask(client: TestClient, device: str = PRINTER, question: str = QUESTION, **headers: str):
    return client.post("/ask", json={"device": device, "question": question}, headers=headers)


def ask_auto(client: TestClient, question: str = QUESTION, **headers: str):
    return client.post("/ask", json={"question": question}, headers=headers)


# --- criterion 1: /devices and /ask ---------------------------------------------------------------


def test_devices_lists_slug_label_brand_model_pages_and_the_manual_url(client: TestClient) -> None:
    response = client.get("/devices")

    assert response.status_code == 200
    devices = response.json()
    assert [d["slug"] for d in devices] == [PRINTER, TV, GADGET]
    assert devices[0] == {
        "slug": PRINTER,
        "label": "Printer",
        "brand": "Epson",
        "model": "ET-2830",
        "pages": 96,
        "url": f"https://example.test/{PRINTER}.pdf",
    }


def test_ask_returns_the_answer_citations_timings_and_cost(
    client: TestClient, model: FakeModel
) -> None:
    response = ask(client)

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["text"] == model.reply
    assert body["citations"] == [{"device": PRINTER, "page": 2}, {"device": PRINTER, "page": 1}]
    assert body["refused"] is False
    assert body["cost_usd"] == 0.0042
    assert body["model"] == "fake-model"
    assert (body["input_tokens"], body["output_tokens"]) == (1200, 80)
    assert body["device"] == PRINTER
    assert set(body["timings"]) == {"embed_s", "search_s", "model_s", "total_s", "detect_s"}
    assert body["timings"]["total_s"] >= body["timings"]["model_s"] > 0


def test_ask_shows_a_refusal_as_refused_without_citations(
    client: TestClient, model: FakeModel
) -> None:
    model.reply = "NOT_FOUND"

    body = ask(client).json()

    assert (body["refused"], body["citations"]) == (True, [])


def test_ask_answers_from_the_selected_device_only(client: TestClient, model: FakeModel) -> None:
    model.reply = f"Voir [{TV} p.1]."  # a page of the TV, while the printer is selected

    assert ask(client, PRINTER).json()["citations"] == []
    assert ask(client, TV).json()["citations"] == [{"device": TV, "page": 1}]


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


# --- a question with no device: detected, or the devices to choose from ---------------------------


def test_no_device_and_one_detected_answers_with_the_device_the_detection_and_its_cost(
    client: TestClient, model: FakeModel
) -> None:
    model.detection = TV
    model.reply = f"Voir [{TV} p.1]."

    response = ask_auto(client)

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["device"] == TV
    assert body["text"] == model.reply
    assert body["citations"] == [{"device": TV, "page": 1}]
    assert body["timings"]["detect_s"] == pytest.approx(DETECT_S, abs=0.03)
    assert body["timings"]["total_s"] >= body["timings"]["detect_s"] + body["timings"]["model_s"]
    assert body["cost_usd"] == pytest.approx(0.0042 + DETECT_COST)
    assert (body["input_tokens"], body["output_tokens"]) == (1200, 80)  # the answer's
    assert (model.detections, model.caps) == (1, [MAX_OUTPUT_TOKENS])


def test_a_device_given_has_no_detection_call_and_no_detection_time_or_cost(
    client: TestClient, model: FakeModel
) -> None:
    body = ask(client, TV).json()

    assert (body["device"], body["timings"]["detect_s"], body["cost_usd"]) == (TV, 0, 0.0042)
    assert model.detections == 0


def test_several_devices_are_200_with_choose_and_no_answer(
    client: TestClient, model: FakeModel
) -> None:
    model.detection = f"{TV}\n{PRINTER}"

    response = ask_auto(client)

    assert response.status_code == 200
    assert response.json() == {"choose": [TV, PRINTER]}
    assert (model.detections, model.caps) == (1, [])  # the detection, never an answering call


def test_no_device_found_offers_every_device_to_choose_from(
    client: TestClient, model: FakeModel
) -> None:
    model.detection = detect_prompt.NONE

    response = ask_auto(client)

    assert response.status_code == 200
    assert response.json() == {"choose": [PRINTER, TV, GADGET]}
    assert (model.detections, model.caps) == (1, [])


def test_the_limit_counts_one_question_whatever_the_number_of_model_calls(
    client: TestClient, model: FakeModel
) -> None:
    statuses = [ask_auto(client).status_code for _ in range(ASK_LIMIT + 1)]

    assert statuses == [200] * ASK_LIMIT + [429]
    assert (model.detections, len(model.caps)) == (ASK_LIMIT, ASK_LIMIT)  # 2 calls per question


# --- the page: its three files --------------------------------------------------------------------

GITHUB = "https://github.com/edaubert42/askmystuff"
TRACK = "https://open.spotify.com/embed/track/7gQn565GPnnoKUcKQ2FSxB"  # Raggamuffin
STATIC = ("page.css", "page.js")


def test_the_home_page_and_its_static_files_are_served(client: TestClient) -> None:
    home = client.get("/")

    assert home.status_code == 200
    assert home.headers["content-type"].startswith("text/html")
    assert '<abbr title="Read The F*** Manual">RTFM</abbr>' in home.text
    assert "Posez la question." in home.text
    for name, kind in zip(STATIC, ("text/css", "javascript"), strict=True):
        response = client.get(f"/static/{name}")
        assert response.status_code == 200, name
        assert kind in response.headers["content-type"], name
        assert response.text.strip(), name


def test_the_page_loads_nothing_from_outside_the_app(client: TestClient) -> None:
    html = client.get("/").text
    files = [html, *(client.get(f"/static/{name}").text for name in STATIC)]

    assert re.findall(r"<script[^>]+src=\"([^\"]+)\"", html) == ["/static/page.js"]
    assert re.findall(r"<link\b[^>]+href=\"([^\"]+)\"", html) == ["/static/page.css"]
    for text in files:
        assert not re.search(r"@import|@font-face|//cdn|googleapis|gstatic", text)
        assert set(re.findall(r"(?:https?:)?//[\w.-]+\.[a-z]{2,}[^\s\"'<>)]*", text)) <= {
            GITHUB,
            TRACK,
        }
    assert f'href="{GITHUB}"' in html


def test_the_served_page_has_the_ragga_button_but_nothing_from_spotify(client: TestClient) -> None:
    html = client.get("/").text
    css = client.get("/static/page.css").text
    script = client.get("/static/page.js").text

    assert "deux méthodes" not in html.lower()
    assert "ragga" in html
    assert "<iframe" not in html
    assert re.findall(r"<script\b", html) == ["<script"]  # page.js alone
    assert "spotify" not in html.lower() and "spotify" not in css.lower()
    assert script.count(TRACK) == 1  # the track is one constant of page.js


# The page's script, run by a real browser against the real app served by uvicorn.


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as p:
        # The Chrome of the machine (GitHub runners have one), else `playwright install chromium`.
        chrome = shutil.which("google-chrome") or shutil.which("chromium")
        browser = p.chromium.launch(executable_path=chrome)
        yield browser
        browser.close()


OpenPage = Callable[..., Page]


@pytest.fixture
def open_page(model: FakeModel, browser: Browser) -> Iterator[OpenPage]:
    """The real app served by uvicorn; `open_page(**context_options)` opens its home page."""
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
    contexts: list[BrowserContext] = []

    def open_home(**options: Any) -> Page:
        context = browser.new_context(base_url=f"http://127.0.0.1:{port}", **options)
        contexts.append(context)
        page = context.new_page()
        page.goto("/")
        return page

    try:
        yield open_home
    finally:
        for context in contexts:
            context.close()
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture
def page(open_page: OpenPage) -> Page:
    return open_page()


def submit(page: Page, question: str = QUESTION) -> None:
    page.fill("#question", question)
    page.press("#question", "Enter")


def hold_the_model(model: FakeModel, monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    release = threading.Event()

    def slow(*args: Any, **kwargs: Any) -> Completion:
        release.wait(10)
        return model.complete(*args, **kwargs)

    monkeypatch.setattr(llm, "complete", slow)
    return release


# --- the empty state ------------------------------------------------------------------------------


def test_the_empty_state_has_the_eyebrow_the_headline_the_lede_and_the_field(page: Page) -> None:
    expect(page.locator(".eyebrow")).to_contain_text("manuels constructeur")
    expect(page.locator("h1")).to_have_text("RTFM ? Plus besoin. Posez la question.")
    expect(page.locator("h1 abbr")).to_have_attribute("title", "Read The F*** Manual")
    expect(page.locator(".lede")).to_contain_text(f"Un LLM peut lire un manuel entier d{APOS}un")
    expect(page.locator("#question")).to_have_attribute("aria-label", "Votre question")
    expect(page.locator("#answer .card")).to_have_count(0)


def test_chips_show_a_french_name_and_an_icon_by_slug_else_the_label_and_a_generic_icon(
    page: Page,
) -> None:
    chips = page.locator("#devices .chip")

    expect(chips).to_have_text(["Auto", "Imprimante", "TV", "Gadget"])
    expect(chips.nth(0).locator("use")).to_have_attribute("href", "#auto")
    expect(chips.nth(1).locator("use")).to_have_attribute("href", "#printer")
    expect(chips.nth(2).locator("use")).to_have_attribute("href", "#tv")
    expect(chips.nth(3).locator("use")).to_have_attribute("href", "#generic")


def test_auto_is_selected_by_default_and_the_page_remembers_a_device_picked(page: Page) -> None:
    chips = page.locator("#devices .chip")
    expect(chips.nth(0)).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#devices .chip[aria-pressed=true]")).to_have_count(1)

    chips.nth(2).click()
    page.reload()

    expect(page.locator("#devices .chip").nth(2)).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#devices .chip").nth(0)).to_have_attribute("aria-pressed", "false")


def test_three_try_questions_fill_the_field_and_pick_their_device(page: Page) -> None:
    tries = page.locator(".try button")
    expect(tries).to_have_count(3)
    expect(page.locator(".try h2")).to_have_text("Essayez")

    page.locator("#devices .chip").nth(2).click()
    tries.nth(0).click()

    expect(page.locator("#question")).to_have_value(
        f"Le voyant d{APOS}encre clignote en orange, que faire ?"
    )
    expect(page.locator("#devices .chip").nth(1)).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#answer .card")).to_have_count(0)  # it fills the field, not asks


# --- loading, answer, refusal ---------------------------------------------------------------------


def test_the_loading_state_shows_the_card_and_the_stages_while_waiting(
    page: Page, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = hold_the_model(model, monkeypatch)
    page.locator("#devices .chip").nth(1).click()  # the printer: nothing to detect

    submit(page)

    card = page.locator("#answer .card[aria-busy=true]")
    expect(card).to_contain_text("Lecture du manuel…")
    expect(card.locator(".skel")).to_have_count(3)
    expect(card.locator(".trace")).to_contain_text("recherche hybride")
    expect(card.locator(".trace")).not_to_contain_text("détection")
    expect(page.locator(".detected .tag")).to_have_text("Imprimante · Epson ET-2830")
    expect(page.locator(".hero")).to_be_hidden()
    release.set()
    expect(page.locator("#answer .card[aria-busy=true]")).to_have_count(0)


def test_the_answer_links_its_pages_to_the_manual_in_a_new_tab(page: Page) -> None:
    submit(page)

    card = page.locator("#answer .card")
    expect(card.locator("p")).to_have_text("Ouvrez le capot p. 2. Puis fermez-le p. 1.")
    pdf = f"https://example.test/{PRINTER}.pdf"
    for link, number in (
        (card.locator("p a.cite"), [2, 1]),
        (card.locator(".sources a.src"), [2, 1]),
    ):
        expect(link).to_have_text([f"p. {n}" for n in number])
        for i, n in enumerate(number):
            expect(link.nth(i)).to_have_attribute("href", f"{pdf}#page={n}")
            expect(link.nth(i)).to_have_attribute("target", "_blank")
            expect(link.nth(i)).to_have_attribute("rel", re.compile("noopener"))
    expect(card.locator(".sources")).to_contain_text("Dans le manuel")


def test_the_trace_shows_each_stage_as_its_share_of_the_total_then_the_cost(page: Page) -> None:
    page.locator("#devices .chip").nth(1).click()  # a device picked: no detection stage
    with page.expect_response("**/ask") as reply:
        submit(page)
    t = reply.value.json()["timings"]

    boxes = page.locator("#answer .card .trace > div")
    expect(boxes).to_have_count(4)
    expect(boxes.nth(0)).to_contain_text("embed")
    expect(boxes.nth(1)).to_contain_text("recherche hybride")
    expect(boxes.nth(1)).to_contain_text("5 passages")
    expect(boxes.nth(2)).to_contain_text("fake-model")
    expect(boxes.nth(2)).to_contain_text("1280 tokens")
    expect(boxes.nth(2).locator("b")).to_have_text(re.compile(r"^\d+(,\d)? (ms|s) · 1280 tokens$"))
    expect(boxes.nth(3)).to_have_text("coût0,004 $")
    for box, stage in zip(range(3), ("embed_s", "search_s", "model_s"), strict=True):
        width = boxes.nth(box).locator("i").evaluate("e => parseFloat(e.style.width)")
        assert width == pytest.approx(100 * t[stage] / t["total_s"], abs=0.1)


def test_with_auto_the_trace_starts_with_the_detection_and_the_cost_adds_it(page: Page) -> None:
    with page.expect_response("**/ask") as reply:
        submit(page)
    t = reply.value.json()["timings"]

    boxes = page.locator("#answer .card .trace > div")
    expect(boxes).to_have_count(5)
    expect(boxes.nth(0)).to_contain_text("détection")
    expect(boxes.nth(0).locator("b")).to_have_text(re.compile(r"^\d+ ms$"))
    expect(boxes.nth(1)).to_contain_text("embed")
    expect(boxes.nth(4)).to_have_text("coût0,005 $")  # 0,0042 + 0,0008
    width = boxes.nth(0).locator("i").evaluate("e => parseFloat(e.style.width)")
    assert width == pytest.approx(100 * t["detect_s"] / t["total_s"], abs=0.1)


def test_a_refusal_says_not_in_the_manual_with_its_trace(page: Page, model: FakeModel) -> None:
    model.reply = "NOT_FOUND"

    submit(page)

    card = page.locator("#answer .card.refused")
    expect(card.locator("h3")).to_have_text("Pas dans le manuel.")
    expect(card).to_contain_text("manuel du Epson ET-2830 ne répondent pas à cette question")
    expect(card).to_contain_text("askmystuff ne devine pas.")
    expect(card.locator("a")).to_have_count(0)
    expect(card.locator(".trace > div")).to_have_count(5)  # with the detection, under Auto


def test_a_failure_is_said_in_french_and_the_field_stays(page: Page, model: FakeModel) -> None:
    model.error = LLMError("quota")

    submit(page)

    expect(page.locator("#answer .card")).to_contain_text("Pas de réponse cette fois")
    expect(page.locator("#question")).to_have_value(QUESTION)


def sent_bodies(page: Page) -> list[dict[str, Any]]:
    """The JSON bodies of the questions the page posts, in order; fills as they are sent."""
    bodies: list[dict[str, Any]] = []

    def record(request: Request) -> None:
        if request.url.endswith("/ask"):
            bodies.append(request.post_data_json or {})

    page.on("request", record)
    return bodies


def test_with_auto_the_question_is_sent_without_a_device_and_the_device_found_is_shown(
    page: Page,
) -> None:
    bodies = sent_bodies(page)

    submit(page)

    detected = page.locator(".detected")
    expect(detected).to_contain_text("Appareil détecté")
    expect(detected.locator(".tag")).to_have_text("Imprimante · Epson ET-2830")
    expect(detected.locator(".tag use")).to_have_attribute("href", "#printer")
    expect(detected.get_by_role("button", name="Changer")).to_be_visible()
    expect(page.locator("#answer .card .sources a.src").first).to_have_attribute(
        "href", f"https://example.test/{PRINTER}.pdf#page=2"
    )
    assert bodies == [{"question": QUESTION}]


def test_with_a_device_picked_the_question_is_sent_with_it_and_nothing_is_detected(
    page: Page, model: FakeModel
) -> None:
    bodies = sent_bodies(page)
    page.locator("#devices .chip").nth(2).click()

    submit(page)

    expect(page.locator(".detected .tag")).to_have_text("TV · Epson 8501")
    expect(page.locator(".detected")).not_to_contain_text("détecté")
    assert bodies == [{"device": TV, "question": QUESTION}]
    assert model.detections == 0


def test_changer_shows_the_chips_and_asks_again_with_the_one_picked(
    page: Page, model: FakeModel
) -> None:
    bodies = sent_bodies(page)
    submit(page)
    expect(page.locator("#devices")).to_be_hidden()

    page.get_by_role("button", name="Changer").click()
    expect(page.locator("#devices")).to_be_visible()
    page.locator("#devices .chip").nth(2).click()  # the TV: no other click, no new submit

    expect(page.locator(".detected .tag")).to_have_text("TV · Epson 8501")
    expect(page.locator("#answer .card .head")).to_contain_text("Réponse")
    assert bodies == [{"question": QUESTION}, {"device": TV, "question": QUESTION}]
    expect(page.locator("#devices")).to_be_hidden()


# --- no device chosen: the card to choose from ----------------------------------------------------


def test_several_devices_show_the_card_to_choose_from_and_a_click_asks_with_that_device(
    page: Page, model: FakeModel
) -> None:
    model.detection = f"{TV}\n{PRINTER}"
    bodies = sent_bodies(page)

    submit(page, "Comment activer le HDMI eARC ?")

    card = page.locator("#answer .card.pick")
    expect(card.locator("h3")).to_have_text("De quel appareil parlez-vous ?")
    expect(card).to_contain_text("Cette question peut concerner deux manuels.")
    options = card.locator("button.opt")
    expect(options).to_have_count(2)
    expect(options.nth(0)).to_contain_text("TV")  # the model's order
    expect(options.nth(0)).to_contain_text("Epson 8501")
    expect(options.nth(0).locator("use")).to_have_attribute("href", "#tv")
    expect(options.nth(1)).to_contain_text("Imprimante")
    expect(page.locator("#answer .card .sources")).to_have_count(0)  # no answer
    assert model.caps == []

    options.nth(0).click()

    expect(page.locator(".detected .tag")).to_have_text("TV · Epson 8501")
    expect(page.locator("#answer .card.pick")).to_have_count(0)
    assert bodies[-1] == {"device": TV, "question": "Comment activer le HDMI eARC ?"}


# --- dark, small screens, motion, keyboard --------------------------------------------------------


def luminance(css_color: str) -> float:
    r, g, b = (int(v) for v in re.findall(r"\d+", css_color)[:3])
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255


@pytest.mark.parametrize("scheme", ["dark", "light"])
def test_the_page_is_dark_in_both_colour_schemes(open_page: OpenPage, scheme: str) -> None:
    page = open_page(color_scheme=scheme)

    body = page.evaluate("getComputedStyle(document.body).backgroundColor")
    ink = page.evaluate("getComputedStyle(document.body).color")
    assert luminance(body) < 0.1 and luminance(ink) > 0.7


@pytest.mark.parametrize("answered", [False, True])
def test_the_page_fits_390_px_wide(open_page: OpenPage, answered: bool) -> None:
    page = open_page(viewport={"width": 390, "height": 844})
    if answered:
        submit(page)
        expect(page.locator("#answer .trace")).to_be_visible()

    assert page.evaluate("document.documentElement.scrollWidth") <= 390


def test_nothing_animates_under_prefers_reduced_motion(
    open_page: OpenPage, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = hold_the_model(model, monkeypatch)
    page = open_page(reduced_motion="reduce")

    submit(page)

    expect(page.locator("#answer .skel").first).to_be_visible()
    assert page.evaluate("document.getAnimations().length") == 0
    release.set()


def test_the_loading_state_animates_otherwise(
    page: Page, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = hold_the_model(model, monkeypatch)

    submit(page)

    expect(page.locator("#answer .skel").first).to_be_visible()
    assert page.evaluate("document.getAnimations().length") > 0
    release.set()


def test_every_control_is_reachable_from_the_keyboard_with_a_visible_focus(page: Page) -> None:
    page.locator("#question").focus()
    ring = "e => [getComputedStyle(e).outlineStyle, parseFloat(getComputedStyle(e).outlineWidth)]"
    for _ in range(8):  # the send button, the four chips, the three questions to try
        page.keyboard.press("Tab")
        style, width = page.evaluate(f"({ring})(document.activeElement)")
        assert style != "none" and width > 0, page.evaluate("document.activeElement.outerHTML")

    page.keyboard.press("Enter")  # on the last question to try
    expect(page.locator("#question")).to_have_value("Comment réinitialiser le casque ?")
    page.locator("#question").focus()
    page.keyboard.press("Tab")
    page.keyboard.press("Enter")  # the send button submits
    expect(page.locator("#answer .card")).to_be_visible()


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


# --- the ragga button: a preview of Raggamuffin, loaded only on click -----------------------------


@pytest.fixture
def ragga(open_page: OpenPage) -> Callable[..., Page]:
    """The home page, with Spotify's embed answered by an empty page: no network needed."""

    def open_ragga(**options: Any) -> Page:
        page = open_page(**options)
        page.context.route(
            "https://open.spotify.com/**", lambda route: route.fulfill(body="<p>embed</p>")
        )
        return page

    return open_ragga


def test_the_ragga_button_sits_at_the_right_of_the_header_with_its_label(page: Page) -> None:
    button = page.locator("header .ragga")

    expect(button).to_have_attribute("aria-expanded", "false")
    expect(button).to_have_attribute("aria-label", "Écouter un extrait : Selah Sue, Raggamuffin")
    expect(button).to_have_text("RAG… ragga ?", use_inner_text=True)
    expect(button.locator(".eq i")).to_have_count(3)
    expect(button.locator("svg use")).to_have_attribute("href", "#play")
    github, box = page.locator("header nav a").bounding_box(), button.bounding_box()
    assert github and box and box["x"] > github["x"]


def test_the_ragga_label_is_short_under_560_px(open_page: OpenPage) -> None:
    page = open_page(viewport={"width": 390, "height": 844})

    expect(page.locator("header .ragga .txt")).to_have_text("ragga ?", use_inner_text=True)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390


def test_nothing_from_spotify_loads_before_the_click(ragga: Callable[..., Page]) -> None:
    page = ragga()
    requests: list[str] = []
    page.on("request", lambda request: requests.append(request.url))
    page.reload()
    page.wait_for_load_state("networkidle")

    assert not [url for url in requests if "spotify" in url]
    expect(page.locator("iframe")).to_have_count(0)


def test_the_click_opens_the_compact_embed_and_a_second_click_removes_it(
    ragga: Callable[..., Page],
) -> None:
    page = ragga()
    button = page.locator("header .ragga")

    button.click()

    frame = page.locator("#tune iframe")
    expect(page.locator("#tune")).to_be_visible()
    expect(frame).to_have_count(1)
    expect(frame).to_have_attribute("src", TRACK)
    expect(frame).to_have_attribute("allow", "encrypted-media")
    expect(frame).to_have_attribute("height", "80")
    expect(button).to_have_attribute("aria-expanded", "true")
    expect(button.locator("svg use")).to_have_attribute("href", "#pause")
    header, panel = page.locator("header").bounding_box(), page.locator("#tune").bounding_box()
    assert header and panel and panel["y"] >= header["y"] + 40  # under the header's bar
    button.click()
    expect(page.locator("iframe")).to_have_count(0)  # removed: the music stops
    expect(page.locator("#tune")).to_be_hidden()
    expect(button).to_have_attribute("aria-expanded", "false")


def test_escape_closes_the_panel_and_removes_the_embed(ragga: Callable[..., Page]) -> None:
    page = ragga()
    page.locator("header .ragga").click()
    expect(page.locator("#tune iframe")).to_have_count(1)

    page.keyboard.press("Escape")

    expect(page.locator("iframe")).to_have_count(0)
    expect(page.locator("#tune")).to_be_hidden()
    expect(page.locator("header .ragga")).to_have_attribute("aria-expanded", "false")


def test_no_sound_starts_without_a_click(ragga: Callable[..., Page]) -> None:
    page = ragga()
    page.keyboard.press("Escape")
    page.locator("#question").focus()
    page.wait_for_timeout(300)
    expect(page.locator("iframe")).to_have_count(0)

    page.locator("header .ragga").click()

    assert "autoplay" not in (page.locator("#tune iframe").get_attribute("src") or "")


def test_the_equaliser_moves_only_while_the_panel_is_open(ragga: Callable[..., Page]) -> None:
    page = ragga()
    bars = "document.querySelector('.ragga .eq').getAnimations({subtree: true}).length"
    assert page.evaluate(bars) == 0

    page.locator("header .ragga").click()
    assert page.evaluate(bars) == 3
    page.locator("header .ragga").click()

    assert page.evaluate(bars) == 0


def test_the_equaliser_stays_still_under_prefers_reduced_motion(ragga: Callable[..., Page]) -> None:
    page = ragga(reduced_motion="reduce")

    page.locator("header .ragga").click()

    expect(page.locator("#tune iframe")).to_have_count(1)
    assert page.evaluate("document.getAnimations({subtree: true}).length") == 0
