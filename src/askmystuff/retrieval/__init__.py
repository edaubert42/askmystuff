"""Hybrid retrieval: the chunks of one device's manual that best match a question.

Two lists, each the 50 best chunks of the selected device: vector similarity (cosine distance on
`embedding`, the question embedded as a query) and French full-text search (`websearch_to_tsquery`
on `tsv`, ranked by `ts_rank_cd`). They are fused by reciprocal rank fusion,
`score = sum of 1 / (60 + rank)` over the lists a chunk is in; a tie goes to the better vector rank.
`manual` reads a device's whole manual instead, in page order.
"""

from dataclasses import dataclass

from askmystuff import db, llm

__all__ = ["LIST_SIZE", "Chunk", "Hit", "manual", "retrieve", "search"]

LIST_SIZE = 50  # chunks kept from each of the two searches
RRF_K = 60

# The device filter is applied after the HNSW scan: `retrieve` turns on iterative scan, which keeps
# scanning until the 50 chunks of this device are found instead of the few among 40 neighbours.
VECTOR_SQL = """
SELECT c.id FROM chunks c
JOIN documents d ON d.id = c.document_id
JOIN devices v ON v.id = d.device_id
WHERE v.slug = %(slug)s AND c.embedding IS NOT NULL
ORDER BY c.embedding <=> %(query)s::vector, c.id
LIMIT %(limit)s
"""

TEXT_SQL = """
SELECT c.id FROM chunks c
JOIN documents d ON d.id = c.document_id
JOIN devices v ON v.id = d.device_id,
     websearch_to_tsquery('french', %(question)s) q
WHERE v.slug = %(slug)s AND c.tsv @@ q
ORDER BY ts_rank_cd(c.tsv, q) DESC, c.id
LIMIT %(limit)s
"""

CHUNKS_SQL = "SELECT id, page, section, text FROM chunks WHERE id = ANY(%s)"

MANUAL_SQL = """
SELECT c.id, c.page, c.section, c.text FROM chunks c
JOIN documents d ON d.id = c.document_id
JOIN devices v ON v.id = d.device_id
WHERE v.slug = %(slug)s
ORDER BY d.id, c.page, c.id
"""


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    page: int
    section: str | None
    text: str
    score: float
    vector_rank: int | None  # 1-based rank in the vector search, None when it did not find it
    text_rank: int | None  # 1-based rank in the full-text search, None when it did not find it


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    page: int
    section: str | None
    text: str


def manual(device_slug: str) -> list[Chunk]:
    """Every chunk of the device's manual, in page order: what `full` mode puts in the prompt."""
    with db.connect() as conn:
        return [Chunk(*row) for row in conn.execute(MANUAL_SQL, {"slug": device_slug})]


def retrieve(device_slug: str, question: str, k: int = 5) -> list[Hit]:
    """The `k` chunks of the device's manual that best match the question, best first."""
    return search(device_slug, question, llm.embed([question], task="query")[0], k)


def search(device_slug: str, question: str, query_vector: list[float], k: int = 5) -> list[Hit]:
    """`retrieve` with the question already embedded, so a caller can time the two apart."""
    query = "[" + ",".join(repr(x) for x in query_vector) + "]"
    with db.connect() as conn, conn.transaction():
        conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        vector_ids = [
            row[0]
            for row in conn.execute(
                VECTOR_SQL, {"slug": device_slug, "query": query, "limit": LIST_SIZE}
            )
        ]
        text_ids = [
            row[0]
            for row in conn.execute(
                TEXT_SQL, {"slug": device_slug, "question": question, "limit": LIST_SIZE}
            )
        ]
        vector_ranks = {chunk_id: rank for rank, chunk_id in enumerate(vector_ids, start=1)}
        text_ranks = {chunk_id: rank for rank, chunk_id in enumerate(text_ids, start=1)}
        scores = {
            chunk_id: sum(
                1 / (RRF_K + ranks[chunk_id])
                for ranks in (vector_ranks, text_ranks)
                if chunk_id in ranks
            )
            for chunk_id in vector_ranks.keys() | text_ranks.keys()
        }
        # Best score first; a tie goes to the better vector rank, a chunk without one comes last.
        best = sorted(
            scores,
            key=lambda i: (-scores[i], vector_ranks.get(i, LIST_SIZE + 1), text_ranks.get(i, 0)),
        )[:k]
        rows = {row[0]: row for row in conn.execute(CHUNKS_SQL, (best,)).fetchall()}
    return [
        Hit(
            chunk_id=i,
            page=rows[i][1],
            section=rows[i][2],
            text=rows[i][3],
            score=scores[i],
            vector_rank=vector_ranks.get(i),
            text_rank=text_ranks.get(i),
        )
        for i in best
    ]
