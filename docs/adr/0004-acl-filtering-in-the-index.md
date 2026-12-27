# ADR 0004: Document-level ACLs enforced inside the index, not by the model

**Status:** Accepted

## Context
Employees may only see documents their groups allow. An agent that writes its own queries makes
it tempting to "tell the model" what the user can access; that is not a security boundary.

## Decision
* ACL groups are set per document at ingest (front matter `acl:` or the API's `acl_groups`) and
  copied onto every chunk.
* The `ToolExecutor` injects the caller's groups into every `vector_search`; the tool schema has no
  field for groups, so the model cannot widen access.
* `MemoryIndex` filters before ranking; `PgVectorIndex` filters in SQL with
  `acl_groups && $groups` on a GIN index, so unauthorised rows never leave Postgres.
* Run traces are owner-only.

## Consequences
* (+) A prompt-injected or confused model still cannot retrieve what the user can't read.
* (+) Unanswerable-by-ACL questions are in the eval set (`u2`) and tested at the index, executor,
  orchestrator and API levels.
* (-) Group-level granularity only; row/field-level rules would need richer policy (e.g. OPA).
* (-) ACL changes require re-ingesting the affected document (the replacement is one transaction).
