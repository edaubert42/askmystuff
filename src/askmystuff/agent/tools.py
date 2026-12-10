"""The agent's tools, and the checks on a call the model wrote.

`list_devices()` returns every device; `search_manual(device, query)` the 5 best passages of that
device's manual from hybrid retrieval. With a user, `remember_device(device)` and `my_devices()`
write and read the devices that user owns (`user_devices`, never another user's). A call the model
got wrong (an unknown tool, a missing or extra argument, an unknown device, a memory tool without
a user) raises `ToolError`, whose message the loop returns to the model.
"""

import json
from dataclasses import dataclass
from typing import Any

from askmystuff import db
from askmystuff.retrieval import retrieve

__all__ = ["MEMORY_TOOLS", "TOOLS", "Device", "Passage", "ToolError", "call", "my_devices"]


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


def my_devices(user: str) -> list[Device]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT slug, label, brand, model FROM user_devices"
            " JOIN devices ON devices.id = device_id WHERE user_id = %s ORDER BY slug",
            (user,),
        )
        return [Device(*row) for row in rows]


def remember_device(user: str, device: str) -> list[Device]:
    """Add the device to the user's devices, once; return all of them."""
    if device not in {d.slug for d in list_devices()}:
        raise ToolError(f"unknown device {device!r}: use a slug from list_devices")
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO user_devices (user_id, device_id)"
            " SELECT %s, id FROM devices WHERE slug = %s ON CONFLICT DO NOTHING",
            (user, device),
        )
    return my_devices(user)


MEMORY_TOOLS: dict[str, tuple[str, ...]] = {"remember_device": ("device",), "my_devices": ()}
TOOLS: dict[str, tuple[str, ...]] = {
    "list_devices": (),
    "search_manual": ("device", "query"),
    **MEMORY_TOOLS,
}


def call(
    tool: str, arguments: dict[str, Any], user: str | None = None
) -> list[Device] | list[Passage]:
    """Run one tool call, after checking its name and its arguments."""
    if tool not in TOOLS:
        raise ToolError(f"unknown tool {tool!r}: use one of {', '.join(TOOLS)}")
    expected = TOOLS[tool]
    valid = all(isinstance(v, str) and v.strip() for v in arguments.values())
    if set(arguments) != set(expected) or not valid:
        takes = ", ".join(expected) + ", each a non-empty string" if expected else "no arguments"
        raise ToolError(f"bad arguments {json.dumps(arguments)}: {tool} takes {takes}")
    if tool in MEMORY_TOOLS and user is None:
        raise ToolError(f"no user: {tool} needs the command's --user")
    if user is not None and tool == "my_devices":
        return my_devices(user)
    if user is not None and tool == "remember_device":
        return remember_device(user, arguments["device"])
    if tool == "list_devices":
        return list_devices()
    return search_manual(arguments["device"], arguments["query"])
