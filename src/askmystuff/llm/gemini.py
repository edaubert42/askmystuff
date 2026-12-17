"""Backend `gemini`: the Gemini API over HTTPS (demo, reference run) and the embeddings."""

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from askmystuff.llm.completion import Completion, LLMError, failure
from askmystuff.llm.prices import cost_usd, price_of

API = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.8-flash"
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSIONS = 768
EMBEDDING_BATCH = 100  # the API's limit per batchEmbedContents call
TASK_TYPES = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY"}
TIMEOUT_S = 300
RETRY_DELAY_S = 2.0
# The free tier embeds 100 texts a minute: ingestion waits the minute out, a question does not.
DOCUMENT_DELAYS_S = (RETRY_DELAY_S, 65.0, 65.0)


class HttpError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _post(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise HttpError(error.code, error.read().decode(errors="replace")[:500]) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise LLMError(f"Gemini API unreachable: {error}") from error


def _call(
    path: str, body: dict[str, Any], delays: tuple[float, ...] = (RETRY_DELAY_S,)
) -> dict[str, Any]:
    """POST to the API, with one retry per delay on HTTP 429 and 5xx."""
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise LLMError("GOOGLE_API_KEY is not set")
    for delay in (*delays, None):
        try:
            return _post(f"{API}/{path}", {"x-goog-api-key": key}, body)
        except HttpError as error:
            retryable = error.status == 429 or error.status >= 500
            if retryable and delay is not None:
                _sleep(delay)
                continue
            raise failure(f"Gemini API failed with {error}") from error
    raise AssertionError("unreachable")  # pragma: no cover


def complete(
    system: str, prompt: str, model: str | None = None, max_output_tokens: int | None = None
) -> Completion:
    model = model or DEFAULT_MODEL
    price_of(model)  # fail before spending anything on an unpriced model
    body: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
    }
    if max_output_tokens is not None:
        # Gemini counts thinking tokens inside maxOutputTokens: a capped call does not think, so
        # the cap bounds the answer alone.
        # shortcut: thinkingBudget 0 is measured on gemini-3.8-flash, not documented for it (its
        # documented levels are low, medium, high); if the API rejects it, use thinkingLevel
        # "low" and add room for thinking to the cap.
        body["generationConfig"] = {
            "maxOutputTokens": max_output_tokens,
            "thinkingConfig": {"thinkingBudget": 0},
        }
    start = time.perf_counter()
    reply = _call(f"models/{model}:generateContent", body)
    latency_s = time.perf_counter() - start
    try:
        candidate: dict[str, Any] = reply["candidates"][0]
        if candidate.get("finishReason") == "MAX_TOKENS":
            # A cut answer breaks its last citation: an error, never a complete-looking answer.
            raise LLMError(f"Gemini answer cut by MAX_TOKENS (cap: {max_output_tokens})")
        parts: list[dict[str, Any]] = candidate["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts)
        usage: dict[str, int] = reply["usageMetadata"]
        input_tokens = usage["promptTokenCount"]
        # Thinking tokens are billed as output.
        output_tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    except (KeyError, IndexError, TypeError) as error:
        raise LLMError(f"Gemini API returned no answer: {json.dumps(reply)[:300]}") from error
    return Completion(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd(model, input_tokens, output_tokens),
        latency_s=latency_s,
        model=model,
    )


def embed(texts: list[str], task: str) -> list[list[float]]:
    if task not in TASK_TYPES:
        raise LLMError(f"unknown embedding task {task!r}: use one of {sorted(TASK_TYPES)}")
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBEDDING_BATCH):
        batch = texts[start : start + EMBEDDING_BATCH]
        body = {
            "requests": [
                {
                    "model": f"models/{EMBEDDING_MODEL}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": TASK_TYPES[task],
                    "outputDimensionality": EMBEDDING_DIMENSIONS,
                }
                for text in batch
            ]
        }
        delays = DOCUMENT_DELAYS_S if task == "document" else (RETRY_DELAY_S,)
        reply = _call(f"models/{EMBEDDING_MODEL}:batchEmbedContents", body, delays)
        try:
            got = [[float(x) for x in e["values"]] for e in reply["embeddings"]]
        except (KeyError, TypeError) as error:
            raise LLMError(
                f"Gemini API returned no embeddings: {json.dumps(reply)[:300]}"
            ) from error
        if len(got) != len(batch):
            raise LLMError(f"Gemini API returned {len(got)} vectors for {len(batch)} texts")
        vectors.extend(got)
    return vectors
