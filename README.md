# Agentic RAG Knowledge Assistant

An **agentic** knowledge assistant: it plans its own research, chooses which tools to call
(internal vector search, live web search, internal APIs), **re-queries when the evidence is
weak**, writes an answer as cited claims, **verifies every claim against the evidence it
cites**, and says "not found" instead of guessing. Powered by Claude (`claude-opus-5-5`).

![CI](https://github.com/SaketOdin/agentic-rag-assistant/actions/workflows/ci.yml/badge.svg)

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

## What's implemented

| Area | Details |
|---|---|
| **Planning** | Query decomposition into self-contained sub-questions with suggested tools (`ara/llm/claude.py`, structured output) |
| **Agent loop** | Manual Claude tool loop: model-chosen, parallel tool calls; assistant content (incl. thinking blocks) passed back unchanged (`ara/llm/claude.py`, `ara/agent/orchestrator.py`) |
| **Stop conditions** | Step budget, tool-call budget, re-query round cap, plus an evidence **sufficiency check** before answering |
| **Tools** | `vector_search` (hybrid BM25 + vectors, RRF; in-memory and pgvector adapters), `web_search` (Anthropic `web_search_20260318` behind a port, allow/deny domains), `call_api` (registry of typed functions, sample directory + ticket backend) |
| **Context assembly** | Merge + dedupe (same ID or same text), RRF across all retrieval calls, per-doc cap, source-type diversity (`ara/agent/evidence.py`) |
| **Citations** | Claims cite numbered evidence; final answer renumbers `[n]` and maps each to `evidence_id`, `chunk_id`/`doc_id`, URL, or API call |
| **Verification** | Deterministic pre-check (missing/invalid citations) + model fact-check per claim; one repair round; unsupported claims removed and reported (`ara/agent/verification.py`) |
| **Access control** | Document-level ACL groups on every chunk, filtered inside the index (SQL `&&` for pgvector); groups come from the caller, never from the model |
| **Tracing & cost** | Per-run trace: plan, every model turn, tool calls with inputs/latency/evidence IDs, verdicts, per-phase tokens (incl. cache reads) and USD cost |
| **Metrics** | Prometheus: runs by outcome, steps, tool calls, re-queries, claim verdicts, tokens, cost, HTTP |
| **API & CLI** | FastAPI: ingest, ask (JSON or **SSE** step stream), get run. CLI: `ara ingest / ask / serve` |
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

HTTP API (`uvicorn ara.main:app` or `docker compose up --build`):

```bash
curl -H "X-API-Key: dev-key" -H "Content-Type: application/json" \
     -d '{"documents":[{"id":"handbook","title":"Handbook","text":"...","acl_groups":["employees"]}]}' \
     localhost:8000/v1/documents
curl -N -H "X-API-Key: dev-key" -H "Content-Type: application/json" \
     -d '{"question":"What is the status of ticket INC-1042?","stream":true}' localhost:8000/v1/ask
curl -H "X-API-Key: dev-key" localhost:8000/v1/runs/<run_id>      # full trace
```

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

The web fixtures describe fictional `*.example` sites, so `--live` keeps the fake web search
unless you pass `--web claude`.

## Project layout

```
ara/
  agent/        orchestrator, tool executor, evidence store + assembly, verification
  llm/          Claude adapter, prompts + JSON schemas, deterministic fake model
  adapters/     embeddings, memory + pgvector indexes, web search, API registry, run store
  ports.py      hexagonal ports (protocols)        container.py  composition root
  api.py main.py cli.py config.py observability.py accounting.py ingest.py
data/           sample docs (with ACL front matter), web + API fixtures
evals/          dataset, metrics, runner
docs/           ARCHITECTURE.md, adr/, INTERVIEW_GUIDE.md
deploy/         k8s manifests, prometheus config
```

## Configuration

All settings are `ARA_`-prefixed environment variables (`ara/config.py`, `.env.example`), e.g.
`ARA_LLM_PROVIDER` (`claude`/`fake`), `ARA_WEB_PROVIDER`, `ARA_WEB_BLOCKED_DOMAINS`,
`ARA_EMBEDDING_PROVIDER` (`fastembed`/`hashing`), `ARA_VECTOR_BACKEND` (`memory`/`postgres`),
`ARA_MAX_STEPS`, `ARA_MAX_REQUERY_ROUNDS`, `ARA_CLAUDE_EFFORT`.

## Limitations

- Run traces are kept in memory (bounded); a multi-replica deployment needs a persistent
  `RunStore` adapter.
- API keys map to users/groups from config; production would use an identity provider.
- The live eval has not been run; quality with the real model is unmeasured.
- The faithfulness metric is a lexical proxy and will under-count paraphrased claims.

Designed and directed by Saket Gupta; code largely written with Claude (AI pair-programmer). Design decisions are documented in `docs/`.

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It installs the dependencies and starts Postgres + pgvector next to it, reachable on `localhost`, so the commands below work as-is:

```bash
pytest -q   # includes the integration tests against the real services
```

Ports forwarded to your machine: 8000. The same setup is built and tested in CI (`.github/workflows/devcontainer.yml`).

## License

MIT - see [LICENSE](LICENSE).
