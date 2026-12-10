"""The MCP server: any MCP client can list the devices and search their manuals.

Two tools, served over stdio: `list_devices` and `search_manual(device, query)`, which returns the
5 best chunks of the device's manual (page, section, text) from hybrid retrieval.
Start it with `uv run python -m askmystuff.mcp_server`.
"""

from dataclasses import dataclass

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from askmystuff import db
from askmystuff.retrieval import retrieve

__all__ = ["server"]

server = MCPServer(
    "askmystuff",
    instructions="Search the manuals of the user's devices. Call list_devices first to get a slug.",
)


@dataclass(frozen=True)
class Device:
    slug: str
    kind: str
    brand: str
    model: str
    label: str


@dataclass(frozen=True)
class Passage:
    page: int
    section: str | None
    text: str


def _devices() -> list[Device]:
    with db.connect() as conn:
        rows = conn.execute("SELECT slug, kind, brand, model, label FROM devices ORDER BY slug")
        return [Device(*row) for row in rows]


@server.tool()
def list_devices() -> list[Device]:
    """The devices whose manual can be searched. Use a device's `slug` in `search_manual`."""
    return _devices()


@server.tool()
def search_manual(device: str, query: str) -> list[Passage]:
    """The 5 passages of a device's manual that best match the query, best first.

    `device` is a slug from `list_devices`. Cite the page when you use a passage.
    """
    slugs = [d.slug for d in _devices()]
    if device not in slugs:
        raise ToolError(f"Unknown device {device!r}: call list_devices, one of {', '.join(slugs)}")
    return [Passage(hit.page, hit.section, hit.text) for hit in retrieve(device, query)]


if __name__ == "__main__":
    server.run()
