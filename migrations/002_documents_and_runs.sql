-- One row per document (its chunks live in ara_chunks) and one per answered question.
ALTER TABLE ara_chunks ADD COLUMN IF NOT EXISTS location TEXT NOT NULL DEFAULT '';

CREATE TABLE IF NOT EXISTS ara_documents (
    id           TEXT PRIMARY KEY,
    title        TEXT        NOT NULL,
    source       TEXT        NOT NULL DEFAULT '',
    acl_groups   TEXT[]      NOT NULL,
    content_hash TEXT        NOT NULL,     -- empty: indexed before this table existed
    version      INT         NOT NULL,
    chunks       INT         NOT NULL,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Documents indexed by an earlier release get a row too, so they can be listed and deleted.
INSERT INTO ara_documents (id, title, source, acl_groups, content_hash, version, chunks)
SELECT DISTINCT ON (doc_id) doc_id, title, source, acl_groups, '', 1, count(*) OVER (PARTITION BY doc_id)
FROM ara_chunks ORDER BY doc_id, ordinal
ON CONFLICT (id) DO NOTHING;

CREATE TABLE IF NOT EXISTS ara_runs (
    run_id     TEXT PRIMARY KEY,
    user_id    TEXT        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    trace      JSONB       NOT NULL,
    feedback   JSONB
);
CREATE INDEX IF NOT EXISTS ara_runs_created_idx ON ara_runs (created_at);
