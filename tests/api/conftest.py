"""The fixtures of the API tests: the app with a fake model, and a real browser on the app."""

import json
import shutil
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
import uvicorn
from fastapi.testclient import TestClient
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from api.support import (
    GADGET,
    PRINTER,
    RESULTS,
    TV,
    FakeModel,
    OpenPage,
    Write,
    add_device,
)
from askmystuff import llm
from askmystuff.api import create_app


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
def results_dir(tmp_path: Path) -> Path:
    """Where the app under test reads its results files: empty until `write` puts one there."""
    return tmp_path


@pytest.fixture
def write(results_dir: Path) -> Write:
    def write_results(name: str = "2026-12-10-gemini.jsonl", rows: list[dict[str, Any]] = RESULTS):
        path = results_dir / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    return write_results


@pytest.fixture
def client(model: FakeModel, results_dir: Path) -> Iterator[TestClient]:
    with TestClient(create_app(results_dir=results_dir)) as client:
        yield client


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
def open_page(model: FakeModel, browser: Browser, results_dir: Path) -> Iterator[OpenPage]:
    """The real app served by uvicorn; `open_page(**context_options)` opens its home page."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(
        create_app(results_dir=results_dir), host="127.0.0.1", port=port, log_level="warning"
    )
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
