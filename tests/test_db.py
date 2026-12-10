"""The schema and the migration runner, against a real Postgres with pgvector.

Each test gets its own throwaway database on the server `DATABASE_URL` points to (conftest.py).
Nothing is skipped: without `DATABASE_URL` the tests fail, so CI cannot pass without a database.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import LiteralString

import psycopg
import pytest

from askmystuff import db


def run_cli(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "askmystuff.db", "migrate"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def run_cli_on(url: str) -> subprocess.CompletedProcess[str]:
    return run_cli({**os.environ, "DATABASE_URL": url})


def scalar(url: str, query: LiteralString) -> object:
    with psycopg.connect(url) as conn:
        row = conn.execute(query).fetchone()
    assert row is not None
    return row[0]


def add_device(conn: psycopg.Connection, slug: str = "phone") -> int:
    row = conn.execute(
        "INSERT INTO devices (slug, kind, brand, model, label) VALUES (%s, 'phone', 'B', 'M', 'L')"
        " RETURNING id",
        (slug,),
    ).fetchone()
    assert row is not None
    return row[0]


def add_document(conn: psycopg.Connection, device_id: int, sha256: str = "a" * 64) -> int:
    row = conn.execute(
        "INSERT INTO documents (device_id, source_url, sha256, pages) VALUES (%s, 'u', %s, 2)"
        " RETURNING id",
        (device_id, sha256),
    ).fetchone()
    assert row is not None
    return row[0]


# --- criterion 1: `python -m askmystuff.db migrate` applies the SQL files in order, once ------


def test_cli_migrate_applies_the_packaged_files_and_records_them(database_url: str) -> None:
    result = run_cli_on(database_url)
    assert result.returncode == 0, result.stderr
    packaged = sorted(p.name for p in db.MIGRATIONS.glob("*.sql"))
    assert packaged, "no migration under src/askmystuff/db/migrations/"
    with psycopg.connect(database_url) as conn:
        recorded = [r[0] for r in conn.execute("SELECT name FROM schema_migrations ORDER BY name")]
    assert recorded == packaged


def test_cli_migrate_twice_is_a_no_op(database_url: str) -> None:
    assert run_cli_on(database_url).returncode == 0
    with psycopg.connect(database_url) as conn:
        before = conn.execute("SELECT name, applied_at FROM schema_migrations").fetchall()
    second = run_cli_on(database_url)
    assert second.returncode == 0, second.stderr
    with psycopg.connect(database_url) as conn:
        after = conn.execute("SELECT name, applied_at FROM schema_migrations").fetchall()
    assert before
    assert before == after


def test_migrate_applies_files_in_name_order_and_skips_the_recorded(
    database_url: str, tmp_path: Path
) -> None:
    (tmp_path / "002_second.sql").write_text("INSERT INTO trail VALUES ('second');")
    (tmp_path / "001_first.sql").write_text(
        "CREATE TABLE trail (step text); INSERT INTO trail VALUES ('first');"
    )
    with psycopg.connect(database_url) as conn:
        assert db.migrate(conn, tmp_path) == ["001_first.sql", "002_second.sql"]
        assert db.migrate(conn, tmp_path) == []
        steps = [r[0] for r in conn.execute("SELECT step FROM trail ORDER BY ctid")]
    assert steps == ["first", "second"]


def test_a_failing_migration_leaves_no_trace_and_the_next_run_retries_it(
    database_url: str, tmp_path: Path
) -> None:
    (tmp_path / "001_bad.sql").write_text("CREATE TABLE half (id int); SELECT nope();")
    with psycopg.connect(database_url) as conn, pytest.raises(psycopg.Error):
        db.migrate(conn, tmp_path)
    assert scalar(database_url, "SELECT to_regclass('half')") is None
    (tmp_path / "001_bad.sql").write_text("CREATE TABLE half (id int);")
    with psycopg.connect(database_url) as conn:
        assert db.migrate(conn, tmp_path) == ["001_bad.sql"]


def test_migrate_without_database_url_says_so() -> None:
    result = run_cli({k: v for k, v in os.environ.items() if k != "DATABASE_URL"})
    assert result.returncode != 0
    assert "DATABASE_URL" in result.stderr


# --- criterion 2: the tables, columns and indexes of docs/DESIGN.md ---------------------------


def columns(url: str, table: str) -> dict[str, str]:
    with psycopg.connect(url) as conn:
        rows = conn.execute(
            "SELECT a.attname, format_type(a.atttypid, a.atttypmod)"
            " FROM pg_attribute a WHERE a.attrelid = %s::regclass AND a.attnum > 0"
            " AND NOT a.attisdropped",
            (table,),
        ).fetchall()
    return dict(rows)


def test_devices_columns(migrated: str) -> None:
    assert set(columns(migrated, "devices")) == {"id", "slug", "kind", "brand", "model", "label"}


def test_documents_columns(migrated: str) -> None:
    assert set(columns(migrated, "documents")) == {
        "id",
        "device_id",
        "source_url",
        "sha256",
        "pages",
        "fetched_at",
    }


def test_user_devices_links_a_user_to_a_device_once_and_goes_with_the_device(
    migrated: str,
) -> None:
    assert set(columns(migrated, "user_devices")) == {"user_id", "device_id"}
    with psycopg.connect(migrated) as conn:
        device = add_device(conn)
        conn.execute("INSERT INTO user_devices VALUES ('alice', %s)", (device,))
        conn.commit()
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute("INSERT INTO user_devices VALUES ('alice', %s)", (device,))
        conn.rollback()
        conn.execute("DELETE FROM devices WHERE id = %s", (device,))
        assert conn.execute("SELECT count(*) FROM user_devices").fetchone() == (0,)


def test_chunks_columns_with_a_768_dimension_embedding(migrated: str) -> None:
    cols = columns(migrated, "chunks")
    assert set(cols) == {"id", "document_id", "page", "section", "text", "embedding", "tsv"}
    assert cols["embedding"] == "vector(768)"
    assert cols["tsv"] == "tsvector"


def test_device_slug_and_document_sha256_are_unique(migrated: str) -> None:
    with psycopg.connect(migrated) as conn:
        device = add_device(conn)
        add_document(conn, device)
        conn.commit()
        with pytest.raises(psycopg.errors.UniqueViolation):
            add_device(conn)
        conn.rollback()
        with pytest.raises(psycopg.errors.UniqueViolation):
            add_document(conn, device)


def test_tsv_is_generated_from_text_with_the_french_config(migrated: str) -> None:
    with psycopg.connect(migrated) as conn:
        doc = add_document(conn, add_device(conn))
        conn.execute(
            "INSERT INTO chunks (document_id, page, text) VALUES (%s, 1, %s)",
            (doc, "Les chevaux mangent des pommes. Erreur E21"),
        )

        def matches(config: str, query: str) -> tuple[object, ...] | None:
            return conn.execute(
                "SELECT count(*) FROM chunks WHERE tsv @@ websearch_to_tsquery(%s::regconfig, %s)",
                (config, query),
            ).fetchone()

        # French stemming turns "chevaux" into "cheval"; an English-config tsv would keep "chevaux".
        assert matches("french", "cheval") == (1,)
        assert matches("french", "E21") == (1,)
        assert matches("english", "chevaux") == (0,)


def test_tsv_cannot_be_written_directly(migrated: str) -> None:
    with psycopg.connect(migrated) as conn:
        doc = add_document(conn, add_device(conn))
        with pytest.raises(psycopg.errors.GeneratedAlways):
            conn.execute(
                "INSERT INTO chunks (document_id, page, text, tsv) VALUES (%s, 1, 'a', 'b')",
                (doc,),
            )


def test_embedding_rejects_the_wrong_dimension(migrated: str) -> None:
    with psycopg.connect(migrated) as conn:
        doc = add_document(conn, add_device(conn))
        with pytest.raises(psycopg.errors.DataException):
            conn.execute(
                "INSERT INTO chunks (document_id, page, text, embedding) VALUES (%s, 1, 'a', %s)",
                (doc, "[0.1,0.1,0.1]"),
            )


def index_definitions(url: str, column: str) -> list[str]:
    with psycopg.connect(url) as conn:
        rows = conn.execute("SELECT indexdef FROM pg_indexes WHERE tablename = 'chunks'").fetchall()
    return [r[0] for r in rows if f"({column}" in r[0]]


def test_embedding_has_an_hnsw_index_and_tsv_a_gin_index(migrated: str) -> None:
    assert any("USING hnsw" in d for d in index_definitions(migrated, "embedding"))
    assert any("USING gin" in d for d in index_definitions(migrated, "tsv"))


def test_nearest_neighbour_search_returns_the_closest_chunk(migrated: str) -> None:
    def vec(first: float) -> str:
        return "[" + ",".join([str(first)] + ["0"] * 767) + "]"

    with psycopg.connect(migrated) as conn:
        doc = add_document(conn, add_device(conn))
        for page, first in ((1, 1.0), (2, -1.0)):
            conn.execute(
                "INSERT INTO chunks (document_id, page, text, embedding) VALUES (%s, %s, 'x', %s)",
                (doc, page, vec(first)),
            )
        row = conn.execute(
            "SELECT page FROM chunks ORDER BY embedding <=> %s::vector LIMIT 1", (vec(0.9),)
        ).fetchone()
    assert row == (1,)


# --- criterion 3: deleting a device deletes its documents and chunks --------------------------


def test_deleting_a_device_deletes_its_documents_and_chunks_only(migrated: str) -> None:
    with psycopg.connect(migrated) as conn:
        gone, kept = add_device(conn, "tv"), add_device(conn, "printer")
        for device, sha in ((gone, "a" * 64), (gone, "b" * 64), (kept, "c" * 64)):
            doc = add_document(conn, device, sha)
            conn.execute(
                "INSERT INTO chunks (document_id, page, text) VALUES (%s, 1, 't'), (%s, 2, 't')",
                (doc, doc),
            )
        conn.execute("DELETE FROM devices WHERE id = %s", (gone,))
        docs = conn.execute("SELECT device_id FROM documents").fetchall()
        chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()
    assert docs == [(kept,)]
    assert chunks == (2,)


# --- one list of devices, read by every stage -------------------------------------------------


def test_devices_returns_every_row_as_a_device_ordered_by_slug(
    migrated: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", migrated)
    with psycopg.connect(migrated, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO devices (slug, kind, brand, model, label) VALUES"
            " ('tv', 'tv', 'Philips', '55OLED', 'Ambilight TV'),"
            " ('phone', 'phone', 'Samsung', 'S25', 'Galaxy S25')"
        )

    assert db.devices() == [
        db.Device("phone", "phone", "Samsung", "S25", "Galaxy S25"),
        db.Device("tv", "tv", "Philips", "55OLED", "Ambilight TV"),
    ]
