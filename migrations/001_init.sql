-- Idempotent schema. {{DIM}} is replaced with ARA_EMBEDDING_DIM at startup.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS ara_chunks (
    id         TEXT PRIMARY KEY,           -- "<doc_id>#<ordinal>", the citation anchor
    doc_id     TEXT   NOT NULL,
    title      TEXT   NOT NULL,
    source     TEXT   NOT NULL DEFAULT '',
    ordinal    INT    NOT NULL,
    text       TEXT   NOT NULL,
    acl_groups TEXT[] NOT NULL,            -- document-level ACL, copied onto every chunk
    embedding  vector({{DIM}}) NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS (to_tsvector('english', title || ' ' || text)) STORED
);

CREATE INDEX IF NOT EXISTS ara_chunks_doc_idx  ON ara_chunks (doc_id);
CREATE INDEX IF NOT EXISTS ara_chunks_acl_gin  ON ara_chunks USING gin (acl_groups);
CREATE INDEX IF NOT EXISTS ara_chunks_tsv_gin  ON ara_chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS ara_chunks_emb_hnsw
    ON ara_chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
