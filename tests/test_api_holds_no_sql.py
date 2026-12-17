"""The API holds no SQL: its three statements live in `db/`, and a test finds a stray one."""

import re
from pathlib import Path

import psycopg
import pytest

from askmystuff import db

ROOT = Path(__file__).parents[1]
API = ROOT / "src/askmystuff/api"
EXECUTE = re.compile(r"\.execute\(")


def sql_calls(folder: Path, root: Path = ROOT) -> list[str]:
    """`path:line` of each `.execute(` in the Python files under `folder`, relative to `root`."""
    return [
        f"{path.relative_to(root)}:{number}"
        for path in sorted(folder.rglob("*.py"))
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if EXECUTE.search(line)
    ]


def test_no_file_under_api_calls_execute():
    assert sql_calls(API) == []


def test_a_file_under_api_calling_execute_is_named_with_its_line(tmp_path: Path):
    (tmp_path / "routes.py").write_text('x = 1\nconn.execute("SELECT 1")\n')
    (tmp_path / "clean.py").write_text("x = 1\n")
    assert sql_calls(tmp_path, tmp_path) == ["routes.py:2"]


@pytest.fixture
def seeded(migrated: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", migrated)
    with psycopg.connect(migrated, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO devices (slug, kind, brand, model, label) VALUES"
            " ('tv', 'tv', 'Philips', '55OLED', 'Ambilight TV'),"
            " ('phone', 'phone', 'Samsung', 'S25', 'Galaxy S25')"
        )
        conn.execute(
            "INSERT INTO documents (device_id, source_url, sha256, pages)"
            " SELECT id, 'https://example.test/a-tv.pdf', 'a', 40 FROM devices WHERE slug = 'tv'"
        )
        conn.execute(
            "INSERT INTO documents (device_id, source_url, sha256, pages)"
            " SELECT id, 'https://example.test/b-tv.pdf', 'b', 2 FROM devices WHERE slug = 'tv'"
        )
    return migrated


def test_listing_gives_each_device_with_its_pages_and_link_in_insertion_order(seeded: str):
    assert db.listing() == [
        db.Listing("tv", "Ambilight TV", "Philips", "55OLED", 42, "https://example.test/a-tv.pdf"),
        db.Listing("phone", "Galaxy S25", "Samsung", "S25", 0, ""),
    ]


def test_device_exists_is_true_for_a_known_slug_only(seeded: str):
    assert db.device_exists("tv") is True
    assert db.device_exists("toaster") is False


def test_ping_answers_on_a_reachable_database(seeded: str):
    db.ping()


def test_ping_raises_when_the_database_is_not_configured(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(db.DatabaseError):
        db.ping()
