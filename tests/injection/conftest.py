"""The database of the injection tests: the manuals of `manuals.py` in a fresh Postgres."""

import pytest

from askmystuff import llm
from injection.manuals import PRINTER, PRINTER_PAGES, TV, TV_PAGES, add_manual, fixed_embed


@pytest.fixture
def manuals(migrated: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """The printer and the TV, `llm.embed` replaced; returns the database URL."""
    monkeypatch.setenv("DATABASE_URL", migrated)
    add_manual(migrated, PRINTER, ("Epson", "EcoTank ET-2830", "Printer"), PRINTER_PAGES)
    add_manual(migrated, TV, ("Philips", "Ambilight TV 8501", "TV"), TV_PAGES)
    monkeypatch.setattr(llm, "embed", fixed_embed)
    return migrated
