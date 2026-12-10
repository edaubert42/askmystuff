"""Ingestion through `ingest.main` (the command line): PDFs generated here, a real Postgres,
the real PDF reading and language detection. Only the embedding call is a fake."""

import hashlib
import json
from pathlib import Path
from typing import Any, LiteralString

import psycopg
import pymupdf
import pytest

from askmystuff import ingest, llm

pytest_plugins = ["test_db"]  # the `database_url` and `migrated` fixtures

SENTENCES = [
    "Nettoyez régulièrement le filtre de l'appareil avec un chiffon doux et légèrement humide.",
    "Débranchez toujours l'appareil du secteur avant de commencer toute opération d'entretien.",
    "Ne plongez jamais l'appareil dans l'eau et n'utilisez aucun produit abrasif sur l'écran.",
    "Si le voyant clignote en rouge, attendez quelques minutes avant de rallumer l'appareil.",
]
LONG_PARAGRAPHS = 7  # about 1000 characters each: the page holds over 6000 in all
# Kinds of page: (heading, paragraphs). The page's font is 11 points, 7 for the long one.
PAGES: dict[str, tuple[str | None, list[str]]] = {
    "install": (
        "Chapitre 1 Installation",
        [
            "Branchez le câble HDMI sur la prise eARC du téléviseur, puis appuyez sur marche.",
            "Pour changer la langue, ouvrez le menu des réglages et choisissez votre langue.",
        ],
    ),
    "suite": (None, ["La procédure se poursuit dans le menu: sélectionnez la source voulue."]),
    "english": ("Chapter 3 Safety", ["Plug the cable into the wall socket and press the button."]),
    "table": (None, ["Le tableau suivant liste les codes d'erreur de l'imprimante et leur sens."]),
    "tiny": (None, ["Page 5"]),
    "long": (
        "Chapitre 2 Entretien",
        [f"Étape {n}. " + " ".join(SENTENCES * 3) for n in range(LONG_PARAGRAPHS)],
    ),
}
MANUAL = ["install", "suite", "english", "table", "tiny", "long"]
TABLE = [("Code", "Signification"), ("E21", "Bourrage papier"), ("E22", "Cartouche vide")]


def make_pdf(path: Path, kinds: list[str]) -> None:
    doc = pymupdf.open()
    for kind in kinds:
        title, paragraphs = PAGES[kind]
        page: Any = doc.new_page()
        size = 7 if kind == "long" else 11
        y = 60.0
        if title:
            page.insert_text((50, 60), title, fontsize=20)
            y = 90
        for text in paragraphs:
            height = (len(text) * size / 990 + 1.5) * size * 1.3
            assert (
                page.insert_textbox(pymupdf.Rect(50, y, 545, y + height), text, fontsize=size) >= 0
            )
            y += height + 10
        assert y < 800, "the test page overflows"
        for row, (code, meaning) in enumerate(TABLE if kind == "table" else []):
            page.insert_text((50, 140 + 20 * row), code)
            page.insert_text((200, 140 + 20 * row), meaning)
            page.draw_line((40, 146 + 20 * row), (400, 146 + 20 * row))
    doc.save(path)  # pyright: ignore[reportUnknownMemberType]


def write_library(root: Path, manuals: dict[str, list[str]]) -> list[str]:
    """The PDFs, `manifest.json` as `fetch` writes it and `manuals.yaml`; return the CLI options."""
    (root / "pdf").mkdir(exist_ok=True)
    manifest: dict[str, Any] = {}
    entries: list[str] = []
    for slug, kinds in manuals.items():
        make_pdf(root / "pdf" / f"{slug}.pdf", kinds)
        body = (root / "pdf" / f"{slug}.pdf").read_bytes()
        manifest[slug] = {"sha256": hashlib.sha256(body).hexdigest(), "pages": len(kinds)}
        entries.append(
            f"- {{slug: {slug}, kind: appliance, brand: Acme, model: M-{slug}, label: L-{slug},"
            f' manual_url: "https://example.com/{slug}.pdf"}}'
        )
    (root / "pdf" / "manifest.json").write_text(json.dumps(manifest))
    (root / "manuals.yaml").write_text("\n".join(entries) + "\n")
    return ["--manuals", str(root / "manuals.yaml"), "--pdf-dir", str(root / "pdf")]


class FakeEmbedder:
    """Stands in for `llm.embed`: records the texts, returns a 768-dimension vector per text."""

    def __init__(self) -> None:
        self.tasks: list[str] = []
        self.texts: list[str] = []

    def __call__(self, texts: list[str], task: str) -> list[list[float]]:
        self.tasks.append(task)
        self.texts += texts
        return [[1.0, float(len(text))] + [0.0] * 766 for text in texts]


@pytest.fixture
def embedder(migrated: str, monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    fake = FakeEmbedder()
    monkeypatch.setattr(llm, "embed", fake)
    monkeypatch.setenv("DATABASE_URL", migrated)
    return fake


@pytest.fixture
def args(tmp_path: Path, embedder: FakeEmbedder) -> list[str]:
    return write_library(tmp_path, {"phone": MANUAL})


def rows(url: str, query: LiteralString) -> list[tuple[Any, ...]]:
    with psycopg.connect(url) as conn:
        return conn.execute(query).fetchall()


def chunks(url: str) -> list[tuple[int, str | None, str]]:
    return rows(url, "SELECT page, section, text FROM chunks ORDER BY page, id")  # pyright: ignore[reportReturnType]


def test_ingest_upserts_the_device_and_the_document_and_stores_chunks(
    migrated: str, args: list[str], tmp_path: Path
) -> None:
    assert ingest.main([*args, "phone"]) == 0
    assert rows(migrated, "SELECT slug, kind, brand, model, label FROM devices") == [
        ("phone", "appliance", "Acme", "M-phone", "L-phone")
    ]
    sha = json.loads((tmp_path / "pdf/manifest.json").read_text())["phone"]["sha256"]
    assert rows(migrated, "SELECT sha256, pages, source_url FROM documents") == [
        (sha, len(MANUAL), "https://example.com/phone.pdf")
    ]
    assert chunks(migrated)


def test_the_slugs_given_are_the_only_manuals_ingested(
    migrated: str, args: list[str], tmp_path: Path
) -> None:
    args = write_library(tmp_path, {"phone": MANUAL, "tv": ["install"]})
    assert ingest.main([*args, "tv"]) == 0
    assert rows(migrated, "SELECT slug FROM devices") == [("tv",)]
    assert ingest.main(args) == 0
    assert sorted(rows(migrated, "SELECT slug FROM devices")) == [("phone",), ("tv",)]


def test_an_unknown_slug_or_a_manual_not_downloaded_fails_and_stores_nothing(
    migrated: str, args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ingest.main([*args, "toaster"]) == 2
    assert "toaster" in capsys.readouterr().err
    (tmp_path / "pdf/phone.pdf").unlink()
    assert ingest.main([*args, "phone"]) == 1
    assert "phone" in capsys.readouterr().err
    assert rows(migrated, "SELECT count(*) FROM documents") == [(0,)]


def test_a_new_version_of_a_manual_replaces_the_old_document_and_its_chunks(
    migrated: str, args: list[str], tmp_path: Path
) -> None:
    assert ingest.main([*args, "phone"]) == 0
    write_library(tmp_path, {"phone": ["table"]})
    assert ingest.main([*args, "phone"]) == 0
    assert rows(migrated, "SELECT count(*) FROM documents") == [(1,)]
    assert [page for page, _, _ in chunks(migrated)] == [1]


def test_a_table_keeps_its_rows_and_the_page_number_is_the_pdf_page(
    migrated: str, args: list[str]
) -> None:
    ingest.main([*args, "phone"])
    table = [text for page, _, text in chunks(migrated) if page == 4]
    assert len(table) == 1
    assert "|E21|Bourrage papier|" in table[0]
    assert "|E22|Cartouche vide|" in table[0]


def test_only_french_pages_with_text_are_kept(migrated: str, args: list[str]) -> None:
    ingest.main([*args, "phone"])
    assert {page for page, _, _ in chunks(migrated)} == {1, 2, 4, 6}  # not the English 3, "Page 5"
    assert all("Plug the cable" not in text for _, _, text in chunks(migrated))


def test_a_long_page_is_split_into_parts_that_keep_its_page_number(
    migrated: str, args: list[str]
) -> None:
    ingest.main([*args, "phone"])
    parts = [text for page, _, text in chunks(migrated) if page == 6]
    assert len(parts) >= 2
    assert all(len(text) <= 6000 for text in parts)
    assert all(f"Étape {n}." in "\n".join(parts) for n in range(LONG_PARAGRAPHS))
    # A paragraph is whole in one part: each has "Étape" once and the last sentence 3 times.
    assert all(text.count("Étape") == text.count("rallumer l'appareil.") // 3 for text in parts)
    assert [page for page, _, _ in chunks(migrated)].count(1) == 1  # a short page is not split


def test_the_section_is_the_heading_at_the_top_or_the_one_carried_over(
    migrated: str, args: list[str]
) -> None:
    ingest.main([*args, "phone"])
    sections = {page: section for page, section, _ in chunks(migrated)}
    assert sections[1] == "Chapitre 1 Installation"
    assert sections[2] == "Chapitre 1 Installation"  # no heading of its own
    assert sections[4] == "Chapitre 1 Installation"  # the English heading is not carried
    assert sections[6] == "Chapitre 2 Entretien"


def test_a_page_before_any_heading_has_no_section(
    migrated: str, embedder: FakeEmbedder, tmp_path: Path
) -> None:
    args = write_library(tmp_path, {"phone": ["suite", "install"]})
    ingest.main([*args, "phone"])
    assert [section for _, section, _ in chunks(migrated)] == [None, "Chapitre 1 Installation"]


def test_the_embedded_text_has_the_section_in_front_and_the_task_is_document(
    migrated: str, args: list[str], embedder: FakeEmbedder
) -> None:
    ingest.main([*args, "phone"])
    assert set(embedder.tasks) == {"document"}
    assert embedder.texts == [f"{s}\n\n{t}" if s else t for _, s, t in chunks(migrated)]
    assert any(t.startswith("Chapitre 1 Installation\n\nLa procédure") for t in embedder.texts)
    # Each chunk stores the vector of its own embedded text (the fake's second value is its length).
    for section, text, embedding in rows(
        migrated, "SELECT section, text, embedding::text FROM chunks"
    ):
        values = embedding.strip("[]").split(",")
        assert (len(values), float(values[1])) == (
            768,
            len(f"{section}\n\n{text}" if section else text),
        )


def test_ingesting_the_same_manual_twice_leaves_the_same_number_of_chunks(
    migrated: str, args: list[str]
) -> None:
    ingest.main([*args, "phone"])
    first = chunks(migrated)
    ingest.main([*args, "phone"])
    assert chunks(migrated) == first
    assert rows(migrated, "SELECT count(*) FROM documents") == [(1,)]
    assert rows(migrated, "SELECT count(*) FROM devices") == [(1,)]
