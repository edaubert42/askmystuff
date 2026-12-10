"""Hybrid retrieval against a real Postgres with pgvector.

Chunks are made by hand and the embedder is a fake whose vectors the test chooses: only the model
call is replaced, the SQL, the indexes and the fusion are real.
"""

import dataclasses

import psycopg
import pytest

from askmystuff import llm
from askmystuff.retrieval import Hit, retrieve

DIMENSIONS = 768
QUESTION = "question"


def vec(*weights: float) -> list[float]:
    """A 768-dimension vector that starts with `weights`: the test picks the geometry."""
    return [*weights, *([0.0] * (DIMENSIONS - len(weights)))]


def literal(vector: list[float]) -> str:
    return "[" + ",".join(str(x) for x in vector) + "]"


class FakeEmbedder:
    def __init__(self, query_vector: list[float]) -> None:
        self.query_vector = query_vector
        self.calls: list[tuple[list[str], str]] = []

    def __call__(self, texts: list[str], task: str) -> list[list[float]]:
        self.calls.append((texts, task))
        return [self.query_vector for _ in texts]


@pytest.fixture
def embedder(migrated: str, monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    """The fake embedder, installed behind `llm.embed`; the question is near `vec(1.0)`."""
    fake = FakeEmbedder(vec(1.0))
    monkeypatch.setattr(llm, "embed", fake)
    monkeypatch.setenv("DATABASE_URL", migrated)
    return fake


class Manual:
    """Inserts chunks of one device, one document."""

    def __init__(self, conn: psycopg.Connection, slug: str) -> None:
        self.conn = conn
        row = conn.execute(
            "INSERT INTO devices (slug, kind, brand, model, label) VALUES (%s, 'k', 'b', 'm', 'l')"
            " RETURNING id",
            (slug,),
        ).fetchone()
        assert row is not None
        row = conn.execute(
            "INSERT INTO documents (device_id, source_url, sha256, pages) VALUES (%s, 'u', %s, 99)"
            " RETURNING id",
            (row[0], slug.ljust(64, "0")),
        ).fetchone()
        assert row is not None
        self.document_id: int = row[0]

    def chunk(
        self,
        page: int,
        text: str = "rien",
        embedding: list[float] | None = None,
        section: str | None = None,
    ) -> int:
        row = self.conn.execute(
            "INSERT INTO chunks (document_id, page, section, text, embedding)"
            " VALUES (%s, %s, %s, %s, %s::vector) RETURNING id",
            (self.document_id, page, section, text, literal(embedding) if embedding else None),
        ).fetchone()
        assert row is not None
        return row[0]


def build(url: str, slug: str = "phone") -> tuple[psycopg.Connection, Manual]:
    conn = psycopg.connect(url, autocommit=True)
    return conn, Manual(conn, slug)


def rrf(*ranks: int | None) -> float:
    return sum(1 / (60 + r) for r in ranks if r is not None)


# --- criterion 1: the shape of the answer ------------------------------------------------------


def test_hit_has_the_chunk_page_section_text_score_and_both_ranks(
    migrated: str, embedder: FakeEmbedder
) -> None:
    conn, manual = build(migrated)
    chunk_id = manual.chunk(7, "Redémarrer le téléphone", vec(1.0), section="Dépannage")
    conn.close()

    [hit] = retrieve("phone", "redémarrer")

    assert hit == Hit(
        chunk_id=chunk_id,
        page=7,
        section="Dépannage",
        text="Redémarrer le téléphone",
        score=rrf(1, 1),
        vector_rank=1,
        text_rank=1,
    )
    assert [f.name for f in dataclasses.fields(Hit)] == [
        "chunk_id",
        "page",
        "section",
        "text",
        "score",
        "vector_rank",
        "text_rank",
    ]


def test_retrieve_returns_5_hits_by_default_and_k_when_given(
    migrated: str, embedder: FakeEmbedder
) -> None:
    conn, manual = build(migrated)
    for page in range(1, 9):
        manual.chunk(page, embedding=vec(1.0, page))
    conn.close()

    assert len(retrieve("phone", QUESTION)) == 5
    assert len(retrieve("phone", QUESTION, k=3)) == 3
    assert len(retrieve("phone", QUESTION, k=20)) == 8


def test_hits_are_sorted_by_score_best_first(migrated: str, embedder: FakeEmbedder) -> None:
    conn, manual = build(migrated)
    for page in range(1, 7):
        manual.chunk(page, embedding=vec(1.0, page))
    conn.close()

    scores = [h.score for h in retrieve("phone", QUESTION, k=6)]

    assert scores == sorted(scores, reverse=True)


# --- criterion 2: vector search -----------------------------------------------------------------


def test_the_question_is_embedded_as_a_query(migrated: str, embedder: FakeEmbedder) -> None:
    conn, manual = build(migrated)
    manual.chunk(1, embedding=vec(1.0))
    conn.close()

    retrieve("phone", "Comment éteindre ?")

    assert embedder.calls == [(["Comment éteindre ?"], "query")]


def test_vector_search_ranks_by_cosine_distance(migrated: str, embedder: FakeEmbedder) -> None:
    conn, manual = build(migrated)
    # Cosine, not Euclidean: the long vector along the query is nearer than the short one beside it.
    far = manual.chunk(1, embedding=vec(0.0, 1.0))
    near = manual.chunk(2, embedding=vec(100.0, 1.0))
    middle = manual.chunk(3, embedding=vec(1.0, 1.0))
    conn.close()

    hits = retrieve("phone", QUESTION)

    assert [h.chunk_id for h in hits] == [near, middle, far]
    assert [h.vector_rank for h in hits] == [1, 2, 3]
    assert all(h.text_rank is None for h in hits)


def test_vector_search_keeps_the_50_nearest_chunks(migrated: str, embedder: FakeEmbedder) -> None:
    conn, manual = build(migrated)
    for page in range(1, 61):
        manual.chunk(page, embedding=vec(1.0, page))
    conn.close()

    hits = retrieve("phone", QUESTION, k=100)

    assert len(hits) == 50
    assert {h.page for h in hits} == set(range(1, 51))  # the 50 nearest: the smallest second axis


# --- criterion 3: full-text search --------------------------------------------------------------


def test_an_error_code_matches_the_chunk_that_contains_it(
    migrated: str, embedder: FakeEmbedder
) -> None:
    conn, manual = build(migrated, "printer")
    # Six chunks nearer to the question than the one with the code: only full-text can lift it.
    for page in range(1, 7):
        manual.chunk(page, "Chargez le papier dans le bac", vec(1.0, page))
    code = manual.chunk(40, "Erreur E21 : la cartouche est vide", vec(1.0, 40.0))
    other = manual.chunk(41, "Erreur E22 : le capot est ouvert", vec(1.0, 41.0))
    conn.close()

    hits = retrieve("printer", "erreur E21")

    assert hits[0].chunk_id == code
    assert hits[0].text_rank == 1
    assert other not in [h.chunk_id for h in hits if h.text_rank is not None]


def test_full_text_search_stems_french_words_and_ranks_with_ts_rank_cd(
    migrated: str, embedder: FakeEmbedder
) -> None:
    conn, manual = build(migrated)
    # No embeddings: only the full-text list exists. "chevaux" and "cheval" share a French stem.
    weak = manual.chunk(1, "Le cheval est un animal. " + "bruit " * 30 + "chevaux")
    strong = manual.chunk(2, "Les chevaux et le cheval : chevaux")
    manual.chunk(3, "Rien à voir")
    conn.close()

    hits = retrieve("phone", "cheval chevaux")

    assert [h.chunk_id for h in hits] == [strong, weak]
    assert [h.text_rank for h in hits] == [1, 2]
    assert all(h.vector_rank is None for h in hits)


def test_the_question_is_read_as_a_web_search_query(migrated: str, embedder: FakeEmbedder) -> None:
    conn, manual = build(migrated)
    with_both = manual.chunk(1, "volume et luminosité")
    only_volume = manual.chunk(2, "volume")
    conn.close()

    assert [h.chunk_id for h in retrieve("phone", "volume -luminosité")] == [only_volume]
    assert [h.chunk_id for h in retrieve("phone", '"volume et luminosité"')] == [with_both]


def test_full_text_search_keeps_the_50_best_chunks(migrated: str, embedder: FakeEmbedder) -> None:
    conn, manual = build(migrated)
    for page in range(1, 61):
        manual.chunk(page, "batterie")
    conn.close()

    assert len(retrieve("phone", "batterie", k=100)) == 50


# --- criterion 4: reciprocal rank fusion --------------------------------------------------------


def test_the_score_is_the_sum_of_1_over_60_plus_rank_in_each_list(
    migrated: str, embedder: FakeEmbedder
) -> None:
    conn, manual = build(migrated)
    both = manual.chunk(1, "wifi", vec(1.0, 1.0))  # vector rank 2, text rank 1 or 2
    vector_only = manual.chunk(2, "rien", vec(1.0))  # vector rank 1
    text_only = manual.chunk(3, "wifi wifi", None)  # text rank 1 or 2
    conn.close()

    hits = {h.chunk_id: h for h in retrieve("phone", "wifi")}

    assert hits[both].vector_rank == 2
    assert {hits[both].text_rank, hits[text_only].text_rank} == {1, 2}
    assert hits[both].score == pytest.approx(rrf(2, hits[both].text_rank))
    assert hits[vector_only].score == pytest.approx(rrf(1))
    assert hits[vector_only].text_rank is None
    assert hits[text_only].vector_rank is None
    assert hits[text_only].score == pytest.approx(rrf(hits[text_only].text_rank))


def test_a_chunk_found_by_one_list_only_still_counts(migrated: str, embedder: FakeEmbedder) -> None:
    conn, manual = build(migrated)
    vector_only = manual.chunk(1, "rien", vec(1.0))
    text_only = manual.chunk(2, "antenne", None)
    conn.close()

    hits = retrieve("phone", "antenne")

    assert {h.chunk_id for h in hits} == {vector_only, text_only}


def test_a_chunk_in_both_lists_beats_chunks_in_one(migrated: str, embedder: FakeEmbedder) -> None:
    conn, manual = build(migrated)
    manual.chunk(1, "rien", vec(1.0))  # vector rank 1 only
    both = manual.chunk(2, "antenne", vec(1.0, 1.0))  # vector rank 2 and text rank 1
    conn.close()

    assert retrieve("phone", "antenne")[0].chunk_id == both


def test_a_tie_is_broken_by_vector_rank(migrated: str, embedder: FakeEmbedder) -> None:
    conn, manual = build(migrated)
    # Same score 1/61, found by one list each. Inserted first, the text-only chunk has the lower id.
    text_only = manual.chunk(1, "antenne", None)
    vector_only = manual.chunk(2, "rien", vec(1.0))
    conn.close()

    hits = retrieve("phone", "antenne")

    assert hits[0].score == pytest.approx(hits[1].score)
    assert [h.chunk_id for h in hits] == [vector_only, text_only]


# --- criterion 5: only the selected device ------------------------------------------------------


def test_a_chunk_of_another_device_is_never_returned_even_when_it_matches_better(
    migrated: str, embedder: FakeEmbedder
) -> None:
    conn, phone = build(migrated, "phone")
    phone_chunk = phone.chunk(1, "rien", vec(0.0, 1.0))
    soundbar = Manual(conn, "soundbar")
    for page in range(1, 4):
        soundbar.chunk(page, "télécommande HDMI eARC", vec(1.0))  # the exact vector and words
    conn.close()

    hits = retrieve("phone", "télécommande HDMI eARC")

    assert [h.chunk_id for h in hits] == [phone_chunk]
    assert {h.page for h in retrieve("soundbar", "télécommande HDMI eARC")} == {1, 2, 3}


def test_the_top_50_is_taken_inside_the_device(migrated: str, embedder: FakeEmbedder) -> None:
    conn, phone = build(migrated, "phone")
    tv = Manual(conn, "tv")
    for page in range(1, 61):  # 60 chunks of the tv, all nearer than the phone's
        tv.chunk(page, "batterie", vec(1.0))
    for page in range(1, 11):
        phone.chunk(page, "batterie", vec(0.0, 1.0))
    conn.close()

    hits = retrieve("phone", "batterie", k=100)

    assert len(hits) == 10
    assert all(h.vector_rank is not None and h.text_rank is not None for h in hits)
