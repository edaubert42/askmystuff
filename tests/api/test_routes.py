"""The routes `/devices`, `/ask`, `/health`, and uvicorn starting the app."""

import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.support import (
    DETECT_COST,
    DETECT_S,
    GADGET,
    PRINTER,
    TV,
    FakeModel,
    ask,
    ask_auto,
)
from askmystuff.api import MAX_OUTPUT_TOKENS
from askmystuff.ask import detect_prompt
from askmystuff.llm import LLMError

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
