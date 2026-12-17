"""The demo's HTTP API and its page: `uv run uvicorn askmystuff.api:app`.

`GET /devices` lists the devices, `POST /ask {question, device?}` returns the `Answer` of `ask()` in
`rag` mode, or `{choose: [slug...]}` when the question names no device and the detection finds
several (or none): the rule is `ask.auto.ask_auto`, the route only maps its result to HTTP.
`GET /` serves the page (`static/page.html`, with `page.css` and `page.js` under
`/static`, nothing loaded from outside the app), `GET /health` checks the database.
Each client IP (the first `X-Forwarded-For` address, else the socket's) may ask 10 questions an
hour, and an answer is capped at `MAX_OUTPUT_TOKENS` tokens. A failed model call is a 502 with a
fixed text; the provider's message goes to the log (`askmystuff.api`, `ERROR`), not to the page.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from askmystuff import db
from askmystuff.api.limiter import RateLimiter
from askmystuff.ask import AskError
from askmystuff.ask.auto import Choose, Resolved, ask_auto
from askmystuff.llm import LLMError

__all__ = ["ASK_LIMIT", "MAX_OUTPUT_TOKENS", "app", "create_app"]

log = logging.getLogger(__name__)

ASK_LIMIT = 10  # questions per client per hour
WINDOW_S = 3600.0
MAX_OUTPUT_TOKENS = 1024
MAX_QUESTION = 500
STATIC = Path(__file__).with_name("static")

DEVICES_SQL = """
SELECT v.slug, v.label, v.brand, v.model,
       COALESCE(SUM(d.pages), 0)::int, COALESCE(MIN(d.source_url), '')
FROM devices v LEFT JOIN documents d ON d.device_id = v.id
GROUP BY v.id ORDER BY v.id
"""


@dataclass(frozen=True)
class Device:
    slug: str
    label: str
    brand: str
    model: str
    pages: int
    url: str  # the manual's PDF


class Question(BaseModel):
    device: str | None = None  # absent: the device is detected
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION)
    ]


class Citation(BaseModel):
    device: str
    page: int


class Timings(BaseModel):
    detect_s: float  # 0 when the device was given
    embed_s: float
    search_s: float
    model_s: float
    total_s: float


class AnswerOut(BaseModel):
    device: str  # the slug that answered
    text: str
    citations: list[Citation]
    refused: bool
    timings: Timings
    cost_usd: float
    input_tokens: int
    output_tokens: int
    model: str


class ChooseOut(BaseModel):
    choose: list[str]  # slugs, most likely first


def to_json(result: Resolved) -> AnswerOut:
    answer = result.answer
    c, t = answer.completion, answer.timings
    detection = result.detection
    detect_s = detection.seconds if detection else 0.0
    return AnswerOut(
        device=result.device,
        text=answer.text,
        citations=[Citation(device=slug, page=page) for slug, page in answer.citations],
        refused=answer.refused,
        timings=Timings(
            detect_s=detect_s,
            embed_s=t.embed_s,
            search_s=t.search_s,
            model_s=t.model_s,
            total_s=t.total_s + detect_s,
        ),
        cost_usd=c.cost_usd + (detection.completion.cost_usd if detection else 0.0),
        input_tokens=c.input_tokens,
        output_tokens=c.output_tokens,
        model=c.model,
    )


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return forwarded or (request.client.host if request.client else "unknown")


def answer_question(limiter: RateLimiter, body: Question, ip: str) -> AnswerOut | ChooseOut:
    if not limiter.allow(ip):
        raise HTTPException(429, f"{ASK_LIMIT} questions per hour: try again later")
    if body.device is not None:
        with db.connect() as conn:
            known = conn.execute("SELECT 1 FROM devices WHERE slug = %s", (body.device,)).fetchone()
        if known is None:
            raise HTTPException(404, f"unknown device {body.device!r}")
    try:
        result = ask_auto(body.question, body.device, "rag", MAX_OUTPUT_TOKENS)
    except AskError as error:
        raise HTTPException(404, str(error)) from error
    return ChooseOut(choose=result.slugs) if isinstance(result, Choose) else to_json(result)


def create_app(clock: Callable[[], float] = time.monotonic) -> FastAPI:
    app = FastAPI(title="askmystuff", docs_url=None, redoc_url=None)
    limiter = RateLimiter(ASK_LIMIT, WINDOW_S, clock)

    @app.exception_handler(LLMError)
    def model_failed(request: Request, error: LLMError) -> JSONResponse:
        log.error("the model could not answer: %s", error)
        return JSONResponse({"detail": "the model could not answer, try again"}, status_code=502)

    @app.exception_handler(db.DatabaseError)
    @app.exception_handler(psycopg.Error)
    def database_failed(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": "the database does not answer"}, status_code=503)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return (STATIC / "page.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, str]:
        with db.connect() as conn:
            conn.execute("SELECT 1")
        return {"status": "ok"}

    @app.get("/devices")
    def devices() -> list[Device]:
        with db.connect() as conn:
            return [Device(*row) for row in conn.execute(DEVICES_SQL)]

    @app.post("/ask")
    def answer(body: Question, request: Request) -> AnswerOut | ChooseOut:
        return answer_question(limiter, body, client_ip(request))

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
