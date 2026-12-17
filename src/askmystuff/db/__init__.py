"""The database: the connection and the migration runner.

`migrate()` applies the plain SQL files of `migrations/` in name order, in one transaction, and
records each one in `schema_migrations`; a file already recorded is never run again. The command
line is `uv run python -m askmystuff.db migrate`. `devices()` is the one list of devices every
stage reads; `listing()`, `device_exists()` and `ping()` are the three statements the API asks.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import LiteralString, cast

import psycopg

__all__ = [
    "MIGRATIONS",
    "DatabaseError",
    "Device",
    "Listing",
    "connect",
    "device_exists",
    "devices",
    "listing",
    "migrate",
    "ping",
]

MIGRATIONS = Path(__file__).parent / "migrations"

# Held for the whole run so two concurrent `migrate` calls cannot apply the same file twice.
LOCK_KEY = 7_449_301


class DatabaseError(Exception):
    """The database cannot be reached as configured."""


def connect() -> psycopg.Connection:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise DatabaseError("DATABASE_URL is not set (see .env.example)")
    return psycopg.connect(url)


@dataclass(frozen=True)
class Device:
    slug: str
    kind: str
    brand: str
    model: str
    label: str


def devices() -> list[Device]:
    """Every device, ordered by slug."""
    with connect() as conn:
        rows = conn.execute("SELECT slug, kind, brand, model, label FROM devices ORDER BY slug")
        return [Device(*row) for row in rows]


@dataclass(frozen=True)
class Listing:
    """A device as the demo lists it: its manual's pages and link."""

    slug: str
    label: str
    brand: str
    model: str
    pages: int
    url: str  # the manual's PDF, empty when no manual is stored


def listing() -> list[Listing]:
    """Every device with the pages and link of its manual, in insertion order."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT v.slug, v.label, v.brand, v.model,"
            " COALESCE(SUM(d.pages), 0)::int, COALESCE(MIN(d.source_url), '')"
            " FROM devices v LEFT JOIN documents d ON d.device_id = v.id"
            " GROUP BY v.id ORDER BY v.id"
        )
        return [Listing(*row) for row in rows]


def device_exists(slug: str) -> bool:
    with connect() as conn:
        row = conn.execute("SELECT 1 FROM devices WHERE slug = %s", (slug,)).fetchone()
    return row is not None


def ping() -> None:
    """Return when the database answers; raise `DatabaseError` or `psycopg.Error` otherwise."""
    with connect() as conn:
        conn.execute("SELECT 1")


def migrate(conn: psycopg.Connection, directory: Path = MIGRATIONS) -> list[str]:
    """Apply the files not yet recorded, all in one transaction; return the names applied.

    A failing file rolls the whole run back, so the next run retries it.
    """
    applied: list[str] = []
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_KEY,))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        done = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}
        for path in sorted(directory.glob("*.sql")):
            if path.name in done:
                continue
            # A file is trusted code of this repository, not input: cast, do not escape.
            conn.execute(cast(LiteralString, path.read_text()))
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
            applied.append(path.name)
    return applied
