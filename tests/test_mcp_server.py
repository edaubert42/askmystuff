"""The MCP server, called through the SDK's client against a real Postgres.

Chunks are made by hand and the embedder is a fake: only the model call is replaced. The tools run
in-process, and one test starts `python -m askmystuff.mcp_server` to check the stdio entry point.
"""

import asyncio
import os
import sys
from typing import Any

import psycopg
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from askmystuff import llm
from askmystuff.mcp_server import server

DIMENSIONS = 768


def vec(*weights: float) -> list[float]:
    return [*weights, *([0.0] * (DIMENSIONS - len(weights)))]


def fake_embed(texts: list[str], task: str) -> list[list[float]]:
    return [vec(1.0) for _ in texts]


@pytest.fixture
def manuals(migrated: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """A database holding two devices; the question is near `vec(1.0)`."""
    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setenv("DATABASE_URL", migrated)
    with psycopg.connect(migrated, autocommit=True) as conn:
        for slug, label in [("phone", "Galaxy S25"), ("tv", "Ambilight TV")]:
            device = conn.execute(
                "INSERT INTO devices (slug, kind, brand, model, label)"
                " VALUES (%s, 'phone', 'Samsung', 'S25', %s) RETURNING id",
                (slug, label),
            ).fetchone()
            assert device is not None
            document = conn.execute(
                "INSERT INTO documents (device_id, source_url, sha256, pages)"
                " VALUES (%s, 'u', %s, 99) RETURNING id",
                (device[0], slug.ljust(64, "0")),
            ).fetchone()
            assert document is not None
            conn.execute(
                "INSERT INTO chunks (document_id, page, section, text, embedding)"
                " VALUES (%s, %s, %s, %s, %s::vector)",
                (document[0], 7, "Dépannage", f"Redémarrer le {slug}", str(vec(1.0))),
            )
    return migrated


def call(tool: str, arguments: dict[str, Any] | None = None) -> Any:
    async def run() -> Any:
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


def test_the_server_offers_list_devices_and_search_manual(manuals: str) -> None:
    async def names() -> set[str]:
        async with Client(server) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    assert asyncio.run(names()) == {"list_devices", "search_manual"}


def test_list_devices_returns_each_device_with_its_slug_and_label(manuals: str) -> None:
    result = call("list_devices")

    assert not result.is_error
    devices = result.structured_content["result"]
    assert {d["slug"]: d["label"] for d in devices} == {"phone": "Galaxy S25", "tv": "Ambilight TV"}


def test_search_manual_returns_page_section_and_text_of_the_selected_device(manuals: str) -> None:
    result = call("search_manual", {"device": "phone", "query": "redémarrer"})

    assert not result.is_error
    assert result.structured_content["result"] == [
        {"page": 7, "section": "Dépannage", "text": "Redémarrer le phone"}
    ]


def test_search_manual_on_an_unknown_device_is_an_error_that_names_list_devices(
    manuals: str,
) -> None:
    result = call("search_manual", {"device": "fridge", "query": "redémarrer"})

    assert result.is_error
    assert "fridge" in result.content[0].text
    assert "list_devices" in result.content[0].text


def test_python_m_askmystuff_mcp_server_serves_the_tools_over_stdio(manuals: str) -> None:
    async def devices() -> Any:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "askmystuff.mcp_server"],
            env={**os.environ, "DATABASE_URL": manuals},
        )
        async with Client(params) as client:
            return await client.call_tool("list_devices")

    result = asyncio.run(devices())

    assert {d["slug"] for d in result.structured_content["result"]} == {"phone", "tv"}
