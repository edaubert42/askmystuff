"""The agent's two tools, and the checks on a call the model wrote.

`list_devices()` returns every device; `search_manual(device, query)` the 5 best passages of that
device's manual from hybrid retrieval. A call the model got wrong (an unknown tool, a missing or
extra argument, an unknown device) raises `ToolError`, whose message the loop returns to the model.
"""

import json
from dataclasses import dataclass
from typing import Any

from askmystuff import db
from askmystuff.retrieval import retrieve

__all__ = ["TOOLS", "Device", "Passage", "ToolError", "call"]


class ToolError(Exception):
    """A tool call the model got wrong; the message tells it what to do instead."""


@dataclass(frozen=True)
class Device:
    slug: str
    label: str
    brand: str
    model: str


@dataclass(frozen=True)
class Passage:
    device: str
    page: int
    section: str | None
    text: str


def list_devices() -> list[Device]:
    with db.connect() as conn:
        rows = conn.execute("SELECT slug, label, brand, model FROM devices ORDER BY slug")
        return [Device(*row) for row in rows]


def search_manual(device: str, query: str) -> list[Passage]:
    if device not in {d.slug for d in list_devices()}:
        raise ToolError(f"unknown device {device!r}: use a slug from list_devices")
    return [Passage(device, h.page, h.section, h.text) for h in retrieve(device, query, k=5)]


TOOLS: dict[str, tuple[str, ...]] = {"list_devices": (), "search_manual": ("device", "query")}


def call(tool: str, arguments: dict[str, Any]) -> list[Device] | list[Passage]:
    """Run one tool call, after checking its name and its arguments."""
    if tool not in TOOLS:
        raise ToolError(f"unknown tool {tool!r}: use one of {', '.join(TOOLS)}")
    expected = TOOLS[tool]
    valid = all(isinstance(v, str) and v.strip() for v in arguments.values())
    if set(arguments) != set(expected) or not valid:
        takes = ", ".join(expected) + ", each a non-empty string" if expected else "no arguments"
        raise ToolError(f"bad arguments {json.dumps(arguments)}: {tool} takes {takes}")
    if tool == "list_devices":
        return list_devices()
    return search_manual(arguments["device"], arguments["query"])
