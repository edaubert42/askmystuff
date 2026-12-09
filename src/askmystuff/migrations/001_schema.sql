-- devices, documents, chunks: the schema of docs/DESIGN.md.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE devices (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    slug text NOT NULL UNIQUE,
    kind text NOT NULL,
    brand text NOT NULL,
    model text NOT NULL,
    label text NOT NULL
);

CREATE TABLE documents (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    device_id bigint NOT NULL REFERENCES devices (id) ON DELETE CASCADE,
    source_url text NOT NULL,
    sha256 text NOT NULL UNIQUE,
    pages integer NOT NULL,
    fetched_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX documents_device_id_idx ON documents (device_id);

CREATE TABLE chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    page integer NOT NULL,
    section text,
    text text NOT NULL,
    embedding vector(768),
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('french', text)) STORED
);
CREATE INDEX chunks_document_id_idx ON chunks (document_id);
CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv);
