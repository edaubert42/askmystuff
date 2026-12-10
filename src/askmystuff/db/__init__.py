"""The database: the connection and the migration runner.

`migrate()` applies the plain SQL files of `migrations/` in name order, in one transaction, and
records each one in `schema_migrations`; a file already recorded is never run again. The command
line is `uv run python -m askmystuff.db migrate`. `devices()` is the one list of devices every
stage reads.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import LiteralString, cast

import psycopg

__all__ = ["MIGRATIONS", "DatabaseError", "Device", "connect", "devices", "migrate"]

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
