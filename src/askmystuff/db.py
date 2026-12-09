"""The database: connection and the migration runner.

`uv run python -m askmystuff.db migrate` applies the plain SQL files of `migrations/` in name
order and records each one in `schema_migrations`; a file already recorded is never run again.
"""

import os
import sys
from pathlib import Path
from typing import LiteralString, cast

import psycopg

MIGRATIONS = Path(__file__).parent / "migrations"

# Held for the whole run so two concurrent `migrate` calls cannot apply the same file twice.
LOCK_KEY = 7_449_301


def connect() -> psycopg.Connection:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is not set (see .env.example)")
    return psycopg.connect(url)


def migrate(conn: psycopg.Connection, directory: Path = MIGRATIONS) -> list[str]:
    """Apply the files not yet recorded, one transaction each; return the names applied."""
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


def main(argv: list[str]) -> int:
    if argv != ["migrate"]:
        print("usage: python -m askmystuff.db migrate", file=sys.stderr)
        return 2
    with connect() as conn:
        applied = migrate(conn)
    print("applied: " + ", ".join(applied) if applied else "nothing to apply")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
