"""Ingestion: each downloaded manual becomes one chunk per French page, with its embedding.

Reads `data/pdf/manifest.json` (written by `fetch`) and `data/manuals.yaml`. For each manual it
upserts the device, replaces the device's document by the one of the manifest's sha256, and
replaces that document's chunks, all in one transaction: a manual that fails keeps its old
chunks. The command line is `uv run python -m askmystuff.ingest [slug ...]`.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

import psycopg

from askmystuff import llm
from askmystuff.db import DatabaseError, connect
from askmystuff.fetch import DEFAULT_MANUALS, DEFAULT_OUT, Manual, ManualsError, load_manuals
from askmystuff.ingest.pages import Chunk, chunks_of

__all__ = ["Chunk", "IngestError", "ingest_manual", "main"]

Embed = Callable[[list[str], str], list[list[float]]]


class IngestError(Exception):
    """One manual cannot be ingested; the message says what to do."""


def _vector(values: list[float]) -> str:
    return "[" + ",".join(repr(float(value)) for value in values) + "]"


def ingest_manual(
    conn: psycopg.Connection,
    manual: Manual,
    pdf_dir: Path,
    manifest: dict[str, Any],
    embed: Embed,
) -> int:
    """Store the manual's chunks; return how many. Raise IngestError if it cannot be read."""
    entry: dict[str, Any] | None = manifest.get(manual.slug)
    path = pdf_dir / f"{manual.slug}.pdf"
    if entry is None or not path.is_file():
        raise IngestError("not downloaded: run `python -m askmystuff.fetch`")
    digest = sha256(path.read_bytes()).hexdigest()  # what the manifest's sha256 says, if current
    chunks = chunks_of(path)
    if not chunks:
        raise IngestError("no French page with text found")
    vectors = embed([chunk.embedded_text for chunk in chunks], "document")
    with conn.transaction():
        row = conn.execute(
            "INSERT INTO devices (slug, kind, brand, model, label) VALUES (%s, %s, %s, %s, %s)"
            " ON CONFLICT (slug) DO UPDATE SET kind = excluded.kind, brand = excluded.brand,"
            " model = excluded.model, label = excluded.label RETURNING id",
            (manual.slug, manual.kind, manual.brand, manual.model, manual.label),
        ).fetchone()
        assert row is not None
        device_id: int = row[0]
        # A new version of the manual replaces the old one: retrieval is by device.
        conn.execute(
            "DELETE FROM documents WHERE device_id = %s AND sha256 <> %s", (device_id, digest)
        )
        row = conn.execute(
            "INSERT INTO documents (device_id, source_url, sha256, pages) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (sha256) DO UPDATE SET source_url = excluded.source_url,"
            " pages = excluded.pages RETURNING id",
            (device_id, manual.manual_url, digest, int(entry["pages"])),
        ).fetchone()
        assert row is not None
        document_id: int = row[0]
        conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO chunks (document_id, page, section, text, embedding)"
                " VALUES (%s, %s, %s, %s, %s::vector)",
                [
                    (document_id, c.page, c.section, c.text, _vector(v))
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
    return len(chunks)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Turn the downloaded manuals into chunks.")
    parser.add_argument("slugs", nargs="*", help="the manuals to ingest (default: all)")
    parser.add_argument("--manuals", type=Path, default=DEFAULT_MANUALS)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        manuals = load_manuals(args.manuals)
    except ManualsError as error:
        print(f"{args.manuals}: {error}", file=sys.stderr)
        return 2
    unknown = sorted(set(args.slugs) - {m.slug for m in manuals})
    if unknown:
        print(f"unknown slug: {', '.join(unknown)}", file=sys.stderr)
        return 2
    chosen = [m for m in manuals if not args.slugs or m.slug in args.slugs]
    try:
        manifest: dict[str, Any] = json.loads((args.pdf_dir / "manifest.json").read_text())
    except (OSError, ValueError):
        manifest = {}
    failed: list[str] = []
    try:
        with connect() as conn:
            for manual in chosen:
                try:
                    count = ingest_manual(conn, manual, args.pdf_dir, manifest, llm.embed)
                except (IngestError, llm.LLMError, psycopg.Error) as error:
                    print(f"{manual.slug}: {error}", file=sys.stderr)
                    failed.append(manual.slug)
                else:
                    print(f"{manual.slug}: {count} chunks")
    except DatabaseError as error:
        print(error, file=sys.stderr)
        return 1
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0
