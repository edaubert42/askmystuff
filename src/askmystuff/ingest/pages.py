"""A PDF to chunks: markdown per page, French pages only, long pages split, with their section.

No database and no model here: `chunks_of()` is a pure function of the file.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, cast

import pymupdf4llm  # pyright: ignore[reportMissingTypeStubs]
from lingua import Language, LanguageDetector, LanguageDetectorBuilder

MIN_CHARS = 30  # A page with less text is a cover, a blank or a page number: skipped.
MAX_CHARS = 6000  # A longer page is split into parts at paragraph boundaries.

# The languages a manual set may mix with French: enough to tell French from its neighbours.
LANGUAGES = (Language.FRENCH, Language.ENGLISH, Language.GERMAN, Language.SPANISH, Language.ITALIAN)
HEADING = re.compile(r"^#{1,6}\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Chunk:
    page: int  # 1-based index in the PDF
    section: str | None
    text: str

    @property
    def embedded_text(self) -> str:
        """What the embedding model reads: the section in front of the text."""
        return f"{self.section}\n\n{self.text}" if self.section else self.text


@cache
def _detector() -> LanguageDetector:
    return LanguageDetectorBuilder.from_languages(*LANGUAGES).build()


def is_french(text: str) -> bool:
    return _detector().detect_language_of(text) == Language.FRENCH


def read_pages(path: Path) -> list[str]:
    """The markdown of each page, in PDF order (tables keep their rows)."""
    result = cast(
        list[dict[str, Any]],
        pymupdf4llm.to_markdown(str(path), page_chunks=True),  # pyright: ignore[reportUnknownMemberType]
    )
    return [str(page["text"]).strip() for page in result]


def headings(markdown: str) -> list[tuple[int, str]]:
    """The headings of a page as (line index, title), bold marks removed."""
    found: list[tuple[int, str]] = []
    for index, line in enumerate(markdown.splitlines()):
        match = HEADING.match(line)
        if match and (title := match.group(1).replace("**", "").strip()):
            found.append((index, title))
    return found


def split(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Pack paragraphs into parts of at most `limit` characters; a paragraph is never cut
    unless it is longer than `limit` alone, then it is cut at spaces."""
    parts: list[str] = []
    current = ""
    for paragraph in (p.strip() for p in text.split("\n\n")):
        for piece in _fit(paragraph, limit):
            if current and len(current) + 2 + len(piece) > limit:
                parts.append(current)
                current = piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current:
        parts.append(current)
    return parts


def _fit(paragraph: str, limit: int) -> Iterator[str]:
    while len(paragraph) > limit:
        cut = paragraph.rfind(" ", 0, limit)
        cut = cut if cut > 0 else limit
        yield paragraph[:cut].rstrip()
        paragraph = paragraph[cut:].lstrip()
    if paragraph:
        yield paragraph


def chunks_of(path: Path) -> list[Chunk]:
    """One chunk per French page, several for a page over MAX_CHARS, each with its section.

    The section is the heading on the first line of the page, else the last heading met on a
    page before (an English page's headings are not carried).
    """
    chunks: list[Chunk] = []
    carried: str | None = None
    for number, markdown in enumerate(read_pages(path), start=1):
        short = len(markdown) < MIN_CHARS
        if not short and not is_french(markdown):
            continue
        found = headings(markdown)
        on_top = bool(found) and found[0][0] == 0
        section = found[0][1] if on_top else carried
        if found:
            carried = found[-1][1]
        if not short:
            chunks.extend(Chunk(number, section, part) for part in split(markdown))
    return chunks
