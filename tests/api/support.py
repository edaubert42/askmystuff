"""What the API tests share: the devices, the fake model and the helpers that talk to the app.

The model calls (`llm.complete`, `llm.embed`) are the only things replaced; the fixtures that
install them are in `conftest.py`.
"""

import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import Page, Request

from askmystuff import llm
from askmystuff.ask import detect_prompt
from askmystuff.llm import Completion

PRINTER = "epson-ecotank-et-2830"  # real slugs: the page names and draws a device by its slug
TV = "philips-tv-8501"
GADGET = "unknown-gadget"
APOS = chr(0x2019)  # the French typographic apostrophe of the page's texts
QUESTION = "Comment recharger l'encre ?"
DETECT_COST = 0.0008
DETECT_S = 0.05  # how long the fake detection takes
GITHUB = "https://github.com/edaubert42/askmystuff"
TRACK = "https://open.spotify.com/embed/track/7gQn565GPnnoKUcKQ2FSxB"  # Raggamuffin
OpenPage = Callable[..., Page]
Write = Callable[..., Path]  # the `write` fixture: a results file in the app's results folder


def row(
    mode: str,
    qid: str,
    kind: str,
    correct: bool,
    seconds: float,
    cost: float,
    *,
    hit: bool | None = None,
    refused: bool = False,
    status: str = "ok",
    model: str = "gemini-test",
) -> dict[str, Any]:
    """One line of a results file, as `eval.run` writes it."""
    ok = status == "ok"
    return {
        "id": qid,
        "device": "epson-ecotank-et-2830",
        "type": kind,
        "mode": mode,
        "status": status,
        "refused": refused if ok else None,
        "verdict": {"correct": correct, "faithful": True, "reason": "x"} if ok else None,
        "recall_hit": hit,
        "timings": {"total_s": seconds} if ok else None,
        "cost_usd": cost if ok else None,
        "model": model if ok else None,
    }


# rag: correctness 3/5 = 60 %, refusals 1/2 = 50 %, recall@5 2/3 = 67 %, median 3 s, median $0.0020
# full: correctness 2/5 = 40 %, refusals 2/2 = 100 %, median 9 s, median $0.0310
RESULTS = [
    row("rag", "q1", "single", True, 2.0, 0.001, hit=True),
    row("rag", "q2", "single", True, 4.0, 0.003, hit=True),
    row("rag", "q3", "two_page", False, 6.0, 0.002, hit=False),
    row("rag", "q4", "no_answer", True, 1.0, 0.001, refused=True),
    row("rag", "q5", "trap", False, 3.0, 0.002, refused=False),
    row("full", "q1", "single", True, 8.0, 0.030),
    row("full", "q2", "single", False, 9.0, 0.031),
    row("full", "q3", "two_page", False, 10.0, 0.032),
    row("full", "q4", "no_answer", True, 7.0, 0.029, refused=True),
    row("full", "q5", "trap", False, 11.0, 0.033, refused=True),
]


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


def ask(client: TestClient, device: str = PRINTER, question: str = QUESTION, **headers: str):
    return client.post("/ask", json={"device": device, "question": question}, headers=headers)


def ask_auto(client: TestClient, question: str = QUESTION, **headers: str):
    return client.post("/ask", json={"question": question}, headers=headers)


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


def sent_bodies(page: Page) -> list[dict[str, Any]]:
    """The JSON bodies of the questions the page posts, in order; fills as they are sent."""
    bodies: list[dict[str, Any]] = []

    def record(request: Request) -> None:
        if request.url.endswith("/ask"):
            bodies.append(request.post_data_json or {})

    page.on("request", record)
    return bodies


def luminance(css_color: str) -> float:
    r, g, b = (int(v) for v in re.findall(r"\d+", css_color)[:3])
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255
