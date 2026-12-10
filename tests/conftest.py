"""Fixtures shared by the tests that need a real Postgres: a fresh empty database per test."""

import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from askmystuff import db


@pytest.fixture
def database_url() -> Iterator[str]:
    base = os.environ.get("DATABASE_URL")
    assert base, (
        "DATABASE_URL is not set: `docker compose up -d --wait`, then export it (.env.example)"
    )
    name = f"askmystuff_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(base, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield make_conninfo(base, dbname=name)
    finally:
        with psycopg.connect(base, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )


@pytest.fixture
def migrated(database_url: str) -> str:
    with psycopg.connect(database_url) as conn:
        db.migrate(conn)
    return database_url
