# Agentic RAG Knowledge Assistant

An **agentic** knowledge assistant: it plans its own research, chooses which tools to call
(internal vector search, live web search, internal APIs), **re-queries when the evidence is
weak**, writes an answer as cited claims, **verifies every claim against the evidence it
cites**, and says "not found" instead of guessing. Powered by Claude (`claude-opus-5-5`).

![CI](https://github.com/SaketOdin/agentic-rag-assistant/actions/workflows/ci.yml/badge.svg)

## Contents

- [The problem](#the-problem)
- [The solution](#the-solution)
- [How this differs from a fixed RAG pipeline](#how-this-differs-from-a-fixed-rag-pipeline)
- [Architecture](#architecture)
- [High-level design](#high-level-design)
- [Low-level design](#low-level-design)
- [Design decisions](#design-decisions)
- [Quick start](#quick-start)
- [What's implemented](#whats-implemented)
- [Claude API usage](#claude-api-usage)
- [Evaluation](#evaluation)
- [Project layout](#project-layout)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Run in a dev container](#run-in-a-dev-container)
- [Glossary](#glossary)
- [License](#license)

## The problem

A normal RAG pipeline searches once and answers from whatever it found. That breaks on real questions:

- **Several questions in one.** "How does our leave policy compare with the legal minimum?" needs an internal document *and* the web.
- **A weak first search.** If the wording differs from the document, the pipeline still answers, from poor evidence.
- **Invented links between sources.** A sentence can carry a citation that does not support it.

The result looks confident and is wrong, which is worse than no answer.

## The solution

An assistant that works like a careful researcher, inside limits set by code:

1. **Plan:** split the question into smaller ones.
2. **Research:** choose between document search, web search and internal APIs, several times if needed.
3. **Judge:** ask whether the evidence is enough. If not, search again with new wording.
4. **Write:** produce separate claims, each pointing to numbered evidence.
5. **Verify:** check each claim against the evidence it cites. Unsupported claims are removed, and if none survive the answer is "not found".

The model chooses *what* to look up. Code decides *how much* it may do and *what it may see*.

## How this differs from a fixed RAG pipeline

My other project, [`enterprise-rag-platform`](https://github.com/SaketOdin/enterprise-rag-platform),
is a classic fixed pipeline: every question runs the same retrieve -> rerank -> generate steps
once. This repo is the agentic counterpart:

| | `enterprise-rag-platform` (fixed) | `agentic-rag-assistant` (this repo) |
|---|---|---|
| Control flow | Same steps for every query | Model picks tools per sub-question; code enforces budgets |
| Sources | Internal documents | Internal docs + live web + structured internal APIs |
| Multi-part / multi-hop | One retrieval for the whole question | Planner decomposes; agent chains calls (find a name, then look it up) |
| Weak retrieval | Answers from whatever came back | Sufficiency check, then bounded re-query with new wording |
| Hallucination control | Prompt rules + citations | Claim-level verification; unsupported claims re-queried or removed |
| Observability | Request metrics and traces | Per-run trace of plan, tool calls, evidence IDs, verdicts, tokens and cost |

## Architecture

```mermaid
flowchart TD
    Q[User query] --> P[Planner: decompose into sub-questions]
    P --> O{Agent orchestrator<br/>model chooses tools}
    O -->|vector_search| VS[(Hybrid BM25 + vector<br/>ACL-filtered)]
    O -->|web_search| WS[Claude server-side<br/>web search]
    O -->|call_api| API[Typed internal APIs<br/>directory, tickets]
    VS --> E[Evidence store<br/>provenance + stable IDs]
    WS --> E
    API --> E
    E --> S{Sufficient?}
    S -->|no, budget left| RQ[Re-query instruction] --> O
    S -->|yes / budget spent| C[Context assembly<br/>merge, dedupe, RRF rank]
    C --> A[Grounded answer<br/>atomic claims + citations]
    A --> V{Verify each claim<br/>against cited evidence}
    V -->|unsupported, budget left| RQ2[Re-query for those claims] --> O
    V -->|done| F[Final answer: supported claims only,<br/>says what it could not verify]
```

## High-level design

### Main parts

| Part | What it is responsible for | Code |
|---|---|---|
| **User** | Sends a question together with the groups they belong to. |  |
| **HTTP API** | Checks who is asking and streams each step. | [`ask`](ara/api.py) |
| **Orchestrator** | Runs the whole research process within fixed limits. | [`AgentOrchestrator`](ara/agent/orchestrator.py) |
| **Reasoning model** | Plans, picks tools, writes the answer and judges claims. | [`ClaudeReasoningModel`](ara/llm/claude.py) |
| **Tool executor** | Checks each tool request before running it. | [`ToolExecutor`](ara/agent/tools.py) |
| **Document index** | Finds passages the user is allowed to read. | [`PgVectorIndex`](ara/adapters/pgvector_index.py) |
| **Web search** | Searches the live web. | [`ClaudeWebSearch`](ara/adapters/web_search.py) |
| **Internal APIs** | Looks up structured facts. | [`ApiRegistry`](ara/adapters/api_registry.py) |
| **Evidence store** | Keeps every passage found, without repeats. | [`EvidenceStore`](ara/agent/evidence.py) |
| **Re-ranker** | Puts the best passages first. | [`LocalReranker`](ara/rerank.py) |
| **Claim checker** | Removes claims their source does not support. | [`finalize`](ara/agent/verification.py) |

### Layers

| Layer | Purpose | Where |
|---|---|---|
| Entry points | Web service, web page and command line | [`api.py`](ara/api.py) [`main.py`](ara/main.py) [`cli.py`](ara/cli.py) [`static`](ara/static) |
| Agent | The research process, evidence and checking | [`ara/agent`](ara/agent) |
| Model adapters | Claude, prompts and an offline stand-in | [`ara/llm`](ara/llm) |
| Source adapters | Search indexes, web, internal APIs and saved runs | [`ara/adapters`](ara/adapters) |
| Loading documents | Reads, splits and stores documents | [`ara/ingest.py`](ara/ingest.py), [`ara/parsers.py`](ara/parsers.py), [`ara/text.py`](ara/text.py) |
| Re-ranking | Second scoring of search results | [`ara/rerank.py`](ara/rerank.py) |
| Shared basics | Data shapes, settings and wiring | [`domain.py`](ara/domain.py) [`ports.py`](ara/ports.py) [`config.py`](ara/config.py) [`container.py`](ara/container.py) [`accounting.py`](ara/accounting.py) [`observability.py`](ara/observability.py) |
| Evaluation | Measures answer quality | [`evals`](evals) |

### Tech stack

| Technology | Used for |
|---|---|
| Python + FastAPI | The web service, a small web page and live progress events |
| Claude | Plans, chooses tools, writes and checks claims |
| Postgres + pgvector | Stores documents, runs and ratings, and searches by meaning |
| BM25 | Classic keyword search, joined with meaning search |
| fastembed | Small local models for meaning search and re-ranking |
| Claude web search | Looks things up on the live web |
| Prometheus, OpenTelemetry | Metrics and traces |

## Low-level design

### Step by step: one question

1. ask() finds the user's groups and starts a run. [`ask`](ara/api.py)
2. run() asks the model for a plan of smaller questions. [`AgentOrchestrator.run`](ara/agent/orchestrator.py)
3. _research() lets the model pick tools until it stops asking or the limit is reached. [`AgentOrchestrator._research`](ara/agent/orchestrator.py)
4. run_all() checks each request and runs the tools. [`ToolExecutor.run_all`](ara/agent/tools.py)
5. Document results are scored again by the re-ranker. [`ToolExecutor._rerank`](ara/agent/tools.py)
6. Results become evidence with a source and a fixed id. [`EvidenceStore.add`](ara/agent/evidence.py)
7. _assess() asks whether the evidence is enough. If not, _requery() searches again. [`AgentOrchestrator._assess`](ara/agent/orchestrator.py)
8. The best evidence is numbered and packed into a size limit. [`assemble_context`](ara/agent/evidence.py)
9. The model writes claims, each pointing to evidence numbers. [`ClaudeReasoningModel.compose`](ara/llm/claude.py)
10. Claims with no source fail at once; the model checks the others. [`precheck`](ara/agent/verification.py)
11. finalize() keeps only supported claims and says what is missing. [`finalize`](ara/agent/verification.py)

### Step by step: loading a document

1. A file arrives from the web page, the API or the command line. Only managers may upload. [`upload`](ara/api.py)
2. The text is read from PDF, Word, Excel, PowerPoint, HTML and others. [`parse`](ara/parsers.py)
3. A fingerprint shows if it is the same file, which is skipped, or a new version. [`IngestionService.ingest_one`](ara/ingest.py)
4. The text is split at its headings into passages. [`chunk_text`](ara/ingest.py)
5. Each passage is turned into numbers that represent its meaning. [`FastEmbedEmbedder.embed_documents`](ara/adapters/embeddings.py)
6. The old version is replaced in one step, with its allowed groups. [`PgVectorIndex.save_document`](ara/adapters/pgvector_index.py)

### Step by step: rating an answer

1. Each run is saved with its plan, sources and cost. [`PgRunStore.save`](ara/adapters/run_store.py)
2. The reader presses thumbs up or down. [`feedback`](ara/api.py)
3. Only the person who asked can see or rate the run. [`_own_run`](ara/api.py)
4. The rating is stored next to the run. [`PgRunStore.set_feedback`](ara/adapters/run_store.py)

### Main data shapes

| Type | Meaning |
|---|---|
| `Principal` | The caller and their groups. Every document search is filtered by these groups |
| `Plan` / `SubQuestion` | The smaller questions and the tools suggested for each |
| `Evidence` | A passage with its source, rank and the tools that found it. Duplicates are merged |
| `Claim` / `DraftAnswer` | One statement and the evidence numbers it cites |
| `ClaimVerdict` | Supported or not, why, and whether code or the model decided |
| `RunTrace` | The complete run: plan, tool calls, verdicts, tokens, cost and feedback |

In Postgres these live in `ara_documents`, `ara_chunks` (with an `acl_groups` array on every chunk, a GIN index on it and an HNSW index on the vectors) and `ara_runs`.

### One run

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant M as Claude
    participant T as Tools
    U->>O: question + groups
    O->>M: plan
    loop until enough evidence or a limit is hit
        M->>T: search documents, web or APIs
        T-->>O: evidence with sources
        O->>M: is this enough?
    end
    O->>M: write claims with citations
    O->>O: reject claims with no valid citation
    O->>M: does the evidence support the rest?
    O-->>U: supported claims, or "not found"
```

### Limits set in code

| Setting | Default | Why |
|---|---|---|
| `max_steps` | 8 | Model turns in the research loop, over all rounds |
| `max_tool_calls` | 16 | Stops expensive wandering |
| `max_requery_rounds` | 2 | Extra searches after a weak result or a failed check |
| `context_max_items` / `context_max_per_doc` | 12 / 3 | One long document cannot crowd out the others |

### Verification rules

1. A claim with no citation, or one that cites evidence not in the context, fails at once. This costs nothing.
2. The model judges the remaining claims against their cited passages.
3. `finalize()` keeps supported claims and renumbers their citations in order of appearance.
4. The outcome is `answered`, `partial` (something was removed or missing, and the answer says so) or `not_found`.

### Search

Meaning and keyword results are merged with Reciprocal Rank Fusion (`k = 60`), then a local re-ranker orders them. Passages are 120 words with 20 words of overlap.

### HTTP API

`POST /v1/ask` (streams events) · `GET /v1/runs/{id}` · `POST /v1/runs/{id}/feedback` · `POST /v1/documents` · `POST /v1/documents/upload` · `GET /v1/documents` · `DELETE /v1/documents/{id}` · `/healthz` `/readyz` `/metrics`

## Design decisions

| Decision | Why |
|---|---|
| The model chooses tools, but code sets the limits | Flexible research without endless loops or cost |
| Permissions are applied inside the search | A private passage never reaches the model, so it cannot leak |
| Check claim by claim | One wrong sentence can be removed without losing the rest |
| A free check before the paid one | Claims with no citation fail without spending money |
| A local re-ranker by default | On 26 reworded questions the right passage came first 88% of the time, against 54% without it |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                               # no network, no API calls
python -m evals.run_eval                                # offline eval + quality gate

# Ask with the offline fake model (no key needed):
ARA_EMBEDDING_PROVIDER=hashing ara ask "Who is the escalation manager in the payments on-call runbook, and what is their email?" \
    --groups employees,engineering --docs data/sample --stream
```

Real runs with Claude (`ant auth login`, or set `ANTHROPIC_API_KEY`):

```bash
pip install -e ".[embeddings]"                          # local fastembed model (downloads once)
export ARA_LLM_PROVIDER=claude ARA_WEB_PROVIDER=claude
ara ask "How many days of annual leave do new employees get?" --docs data/sample
```

Or open http://localhost:8000 and use the page (`dev-key` is the development API key).

HTTP API (`uvicorn ara.main:app` or `docker compose up --build`):

```bash
curl -H "X-API-Key: dev-key" -H "Content-Type: application/json" \
     -d '{"documents":[{"id":"handbook","title":"Handbook","text":"...","acl_groups":["employees"]}]}' \
     localhost:8000/v1/documents
curl -H "X-API-Key: dev-key" -F "file=@travel-policy.pdf" -F "acl_groups=employees" \
     localhost:8000/v1/documents/upload
curl -N -H "X-API-Key: dev-key" -H "Content-Type: application/json" \
     -d '{"question":"What is the status of ticket INC-1042?","stream":true}' localhost:8000/v1/ask
curl -H "X-API-Key: dev-key" localhost:8000/v1/runs/<run_id>      # full trace
```

## What's implemented

| Area | Details |
|---|---|
| **Planning** | Query decomposition into self-contained sub-questions with suggested tools (`ara/llm/claude.py`, structured output) |
| **Agent loop** | Manual Claude tool loop: model-chosen, parallel tool calls; assistant content (incl. thinking blocks) passed back unchanged (`ara/llm/claude.py`, `ara/agent/orchestrator.py`) |
| **Stop conditions** | Step budget, tool-call budget, re-query round cap, plus an evidence **sufficiency check** before answering |
| **Documents** | Upload PDF, Word, Excel, PowerPoint, HTML, CSV, JSON, Markdown or text through the API, the web page or the CLI. The same file again is skipped, a changed one becomes a new version, and an update keeps its readers unless new ones are given (`ara/ingest.py`, `ara/parsers.py`) |
| **Tools** | `vector_search` (hybrid BM25 + vectors, RRF, optional reranker; in-memory and pgvector adapters), `web_search` (Anthropic `web_search_20260318` behind a port, allow/deny domains), `call_api` (registry of typed functions, sample directory + ticket backend) |
| **Context assembly** | Merge + dedupe (same ID or same text), RRF across all retrieval calls, per-doc cap, source-type diversity (`ara/agent/evidence.py`) |
| **Citations** | Claims cite numbered evidence; final answer renumbers `[n]` and maps each to `evidence_id`, `chunk_id`/`doc_id` with its page, slide, sheet or section, URL, or API call |
| **Verification** | Deterministic pre-check (missing/invalid citations) + model fact-check per claim; one repair round; unsupported claims removed and reported (`ara/agent/verification.py`) |
| **Access control** | Document-level ACL groups on every chunk, filtered inside the index (SQL `&&` for pgvector); groups come from the caller, never from the model |
| **Tracing & cost** | Per-run trace: plan, every model turn, tool calls with inputs/latency/evidence IDs, verdicts, per-phase tokens (incl. cache reads) and USD cost |
| **Feedback** | Readers rate an answer; the rating is stored with the run. With Postgres, runs are kept for `ARA_RUN_RETENTION_DAYS` (90) |
| **Metrics** | Prometheus: runs by outcome, steps, tool calls, re-queries, claim verdicts, tokens, cost, HTTP |
| **API & CLI** | FastAPI: ingest, upload, list, delete, ask (JSON or **SSE** step stream), get run, feedback, and a small web page at `/`. CLI: `ara ingest / documents / delete / ask / serve` |
| **Evals** | 21 questions over bundled docs (single-hop, multi-hop, needs-web, needs-API, unanswerable incl. ACL-denied); correctness, citation precision/recall, faithfulness, refusal accuracy; CI gate with a scripted fake model; `--live` for real runs |
| **Delivery** | Multi-stage non-root Docker image, docker-compose (pgvector + Prometheus), Kubernetes manifests (HPA, PDB, hardened pod), GitHub Actions (lint, types, tests, eval gate, pgvector integration, image build) |

## Claude API usage

Every request uses the official `anthropic` SDK on `client.beta.messages` with
`model="claude-opus-5-5"`, `thinking={"type": "adaptive"}`, `output_config={"effort": "medium"}`
(configurable), `betas=["server-side-fallback-2026-07-01"]` and `fallbacks="default"`. The
system prompt and tool definitions are prompt-cached. `stop_reason` is checked before content is
used (`refusal`, `max_tokens`, `pause_turn`). Tool choice stays `auto`; client tools use
`strict: true`, and because research turns are streamed with `eager_input_streaming: true`,
every tool input is validated against its JSON schema before it runs. No `budget_tokens`, no
sampling parameters, no assistant prefill. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Evaluation

`python -m evals.run_eval` runs the agent over `evals/dataset.jsonl` (21 questions) against the
bundled sample corpus. In CI it uses `HeuristicFakeModel`, a deterministic rule-based stand-in
for Claude that drives the real orchestrator, tools, index, ACLs, assembly, citation mapping and
verification. **The offline numbers therefore test the pipeline, not a model's intelligence**:
the fake is lexical, and the dataset wording is one it can handle. Treat a drop in the offline
gate as a regression in the plumbing.

Offline run (fake model), as produced by the command above:

| Metric | Offline (fake model) | Gate |
|---|---|---|
| Answer correctness | 1.00 | >= 0.90 |
| Citation precision | 1.00 | >= 0.90 |
| Citation recall | 1.00 | >= 0.90 |
| Faithfulness (lexical) | 1.00 | >= 0.95 |
| Refusal accuracy | 1.00 | >= 0.95 |

Live run with Claude (`python -m evals.run_eval --live`): **not run yet - this table is
intentionally empty.**

| Metric | Live (claude-opus-5-5) |
|---|---|
| Answer correctness | _not run_ |
| Citation precision | _not run_ |
| Citation recall | _not run_ |
| Faithfulness (lexical) | _not run_ |
| Refusal accuracy | _not run_ |
| Mean steps / cost per question | _not run_ |

### Search quality

`python -m evals.retrieval_eval --compare` measures search alone: 26 questions worded differently
from the documents, 20 passages, real local models, no API key. "First" is how often the right
passage came first.

| Embeddings | Reranker | First | Top 3 | MRR |
|---|---|---|---|---|
| hashing (offline) | none | 31% | 46% | 0.41 |
| hashing (offline) | local cross-encoder | 69% | 77% | 0.73 |
| fastembed (default) | none | 54% | 92% | 0.73 |
| fastembed (default) | **local cross-encoder (default)** | **88%** | **100%** | **0.94** |

So the local reranker is on by default next to real embeddings (`ARA_RERANKER=auto`). The sample
is small; measure again with your own documents. CI fails if the default falls below 80% first.

The web fixtures describe fictional `*.example` sites, so `--live` keeps the fake web search
unless you pass `--web claude`.

## Project layout

```
ara/
  agent/        orchestrator, tool executor, evidence store + assembly, verification
  llm/          Claude adapter, prompts + JSON schemas, deterministic fake model
  adapters/     embeddings, memory + pgvector indexes, web search, API registry, run store
  ports.py      hexagonal ports (protocols)        container.py  composition root
  api.py main.py cli.py config.py observability.py accounting.py
  ingest.py parsers.py rerank.py   static/  the web page
data/           sample docs (with ACL front matter), web + API fixtures
evals/          dataset, metrics, runner
docs/           ARCHITECTURE.md, adr/, INTERVIEW_GUIDE.md
deploy/         k8s manifests, prometheus config
```

## Configuration

All settings are `ARA_`-prefixed environment variables (`ara/config.py`, `.env.example`), e.g.
`ARA_LLM_PROVIDER` (`claude`/`fake`), `ARA_WEB_PROVIDER`, `ARA_WEB_BLOCKED_DOMAINS`,
`ARA_EMBEDDING_PROVIDER` (`fastembed`/`hashing`), `ARA_VECTOR_BACKEND` (`memory`/`postgres`),
`ARA_RERANKER` (`auto`/`none`/`local`/`voyage`), `ARA_MAX_UPLOAD_MB`, `ARA_RUN_RETENTION_DAYS`,
`ARA_MAX_STEPS`, `ARA_MAX_REQUERY_ROUNDS`, `ARA_CLAUDE_EFFORT`.

<details>
<summary>All 46 settings with their defaults</summary>

From [`ara/config.py`](ara/config.py):

| Environment variable | Default | Notes |
|---|---|---|
| `ARA_ENV` | `dev` |  |
| `ARA_SERVICE_NAME` | `agentic-rag-assistant` |  |
| `ARA_LLM_PROVIDER` | `fake` |  |
| `ARA_CLAUDE_MODEL` | `claude-opus-5-5` |  |
| `ARA_CLAUDE_EFFORT` | `medium` |  |
| `ARA_CLAUDE_MAX_TOKENS` | `16000` | non-streaming structured calls |
| `ARA_CLAUDE_RESEARCH_MAX_TOKENS` | `32000` | streamed tool-loop turns |
| `ARA_CLAUDE_FALLBACKS` | `True` | server-side refusal fallback (beta) |
| `ARA_CLAUDE_EAGER_INPUT_STREAMING` | `True` |  |
| `ARA_WEB_PROVIDER` | `fake` |  |
| `ARA_WEB_ALLOWED_DOMAINS` | empty | comma-separated; mutually exclusive with blocked |
| `ARA_WEB_BLOCKED_DOMAINS` | empty |  |
| `ARA_WEB_MAX_USES` | `3` |  |
| `ARA_WEB_MAX_RESULTS` | `5` |  |
| `ARA_WEB_FIXTURES_PATH` | `data/web_fixtures.json` |  |
| `ARA_API_FIXTURES_PATH` | `data/api_fixtures.json` |  |
| `ARA_EMBEDDING_PROVIDER` | `fastembed` |  |
| `ARA_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` |  |
| `ARA_EMBEDDING_DIM` | `384` |  |
| `ARA_VECTOR_BACKEND` | `memory` |  |
| `ARA_DATABASE_URL` | `postgresql://ara:ara@localhost:5432/ara` |  |
| `ARA_CHUNK_WORDS` | `120` |  |
| `ARA_CHUNK_OVERLAP_WORDS` | `20` |  |
| `ARA_RRF_K` | `60` |  |
| `ARA_MAX_UPLOAD_MB` | `25` |  |
| `ARA_RERANKER` | `auto` |  |
| `ARA_RERANK_MODEL` | empty | empty: the provider's default below |
| `ARA_RERANK_CANDIDATES` | `20` | passages the reranker reads per search |
| `ARA_VOYAGE_API_KEY` | `None` |  |
| `ARA_MAX_STEPS` | `8` | model turns in the research loop, across all rounds |
| `ARA_MAX_TOOL_CALLS` | `16` |  |
| `ARA_MAX_REQUERY_ROUNDS` | `2` | sufficiency- or verification-triggered re-queries |
| `ARA_SEARCH_TOP_K` | `5` |  |
| `ARA_CONTEXT_MAX_ITEMS` | `12` |  |
| `ARA_CONTEXT_MAX_PER_DOC` | `3` |  |
| `ARA_PRICE_INPUT_PER_MTOK` | `4.0` |  |
| `ARA_PRICE_OUTPUT_PER_MTOK` | `20.0` |  |
| `ARA_PRICE_CACHE_WRITE_PER_MTOK` | `5.0` |  |
| `ARA_PRICE_CACHE_READ_PER_MTOK` | `0.2` |  |
| `ARA_PRICE_WEB_SEARCH_PER_1K` | `10.0` |  |
| `ARA_API_KEYS` | long, see the file |  |
| `ARA_INGEST_GROUP` | `kb-admins` |  |
| `ARA_RUN_STORE_MAX_RUNS` | `1000` | in-memory store |
| `ARA_RUN_RETENTION_DAYS` | `90` | Postgres store |
| `ARA_OTEL_ENABLED` | `False` |  |
| `ARA_OTEL_ENDPOINT` | `http://localhost:4317` |  |

</details>

## Limitations

- Scanned pages have no text to read; the upload says which pages were skipped. There is no OCR.
- Uploads are read and embedded during the request, so a very large file keeps the caller waiting.
- `ARA_VECTOR_BACKEND=memory` forgets documents and runs on restart; use `postgres` to keep them.
- API keys map to users/groups from config; production would use an identity provider.
- The live eval has not been run; quality with the real model is unmeasured.
- The faithfulness metric is a lexical proxy and will under-count paraphrased claims.

Design decisions are documented in `docs/`.

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It installs the dependencies and starts Postgres + pgvector next to it, reachable on `localhost`, so the commands below work as-is:

```bash
pytest -q   # includes the integration tests against the real services
```

Ports forwarded to your machine: 8000. The same setup is built and tested in CI (`.github/workflows/devcontainer.yml`).

## Glossary

| Word | Meaning |
|---|---|
| **RAG** | Finding relevant text first, then letting the model answer from it |
| **Agentic** | The model decides the next step, instead of following a fixed order |
| **Chunk** | A small piece of a document |
| **ACL** | A list of who may see something |
| **Evidence** | A passage that was found, together with where it came from |
| **Re-ranker** | A second, more careful scoring of the search results |
| **Reciprocal rank fusion** | A simple way to merge two ranked lists into one |

## License

MIT - see [LICENSE](LICENSE).
