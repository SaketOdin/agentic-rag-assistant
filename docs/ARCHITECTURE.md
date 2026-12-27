# Architecture

## Goals

1. Answer questions from internal documents, the public web and internal systems, **with
   citations a reader can check**.
2. Let the model decide *how* to research (which tool, which query, when to chain), while code
   keeps control of *budgets, permissions, stop conditions and verification*.
3. Prefer "not found" over a confident guess.
4. Make every run inspectable after the fact: what was planned, called, retrieved, judged and spent.

## Components (hexagonal)

```mermaid
flowchart LR
    subgraph Inbound
        API[FastAPI<br/>ara/api.py]
        CLI[CLI<br/>ara/cli.py]
        EVAL[Eval runner<br/>evals/run_eval.py]
    end
    subgraph Core["Agent core (no I/O knowledge)"]
        ORC[AgentOrchestrator]
        EX[ToolExecutor<br/>validation, ACL, budget]
        EVS[EvidenceStore +<br/>assemble_context]
        VER[precheck / finalize]
    end
    subgraph Ports
        RM[[ReasoningModel]]
        VI[[VectorIndex]]
        WSP[[WebSearch]]
        EMB[[Embedder]]
        RS[[RunStore]]
        RK[[Reranker]]
    end
    subgraph Adapters
        CL[ClaudeReasoningModel]
        FK[HeuristicFakeModel]
        MI[MemoryIndex]
        PG[PgVectorIndex]
        CWS[ClaudeWebSearch<br/>web_search_20260318]
        FWS[FakeWebSearch]
        FE[FastEmbed / Hashing]
        REG[ApiRegistry + backend]
        MRS[MemoryRunStore / PgRunStore]
        RR[Local cross-encoder / Voyage]
    end
    API & CLI & EVAL --> ORC
    ORC --> RM & RS
    ORC --> EX --> VI & WSP & EMB & REG & RK
    EX --> EVS
    ORC --> EVS & VER
    RM -.-> CL & FK
    VI -.-> MI & PG
    WSP -.-> CWS & FWS
    EMB -.-> FE
    RS -.-> MRS
    RK -.-> RR
```

`ara/container.py` is the only module that knows which adapter backs which port. Tests swap in
`ScriptedModel`, `FakeAnthropic` (a recorded stand-in for the SDK client) or the heuristic fake.

## One run, step by step

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant M as Claude
    participant T as ToolExecutor
    participant S as Sources
    U->>O: question (+ principal from API key)
    O->>M: plan (structured output)
    M-->>O: sub-questions + suggested tools
    loop research (step budget)
        O->>M: research turn (tools, cached system)
        M-->>O: tool_use blocks (parallel) or end_turn
        O->>T: validate + run (ACL injected)
        T->>S: vector / web / API
        S-->>T: results
        T-->>O: evidence (IDs, provenance)
        O->>M: all tool_results in one user message
    end
    O->>M: sufficiency check over assembled context
    alt insufficient and budget left
        O->>M: re-query instruction (same conversation)
    end
    O->>M: compose claims with [n] citations
    O->>O: deterministic pre-check
    O->>M: verify remaining claims vs cited evidence only
    alt unsupported claims and budget left
        O->>M: re-query for those claims, then compose + verify again
    end
    O-->>U: supported claims + citations + what couldn't be verified
```

With `stream=true` every arrow back to the orchestrator becomes an SSE event (`plan`,
`model_turn`, `tool_result`, `sufficiency`, `requery`, `draft`, `verification`, `answer`,
`done`). The same events are stored in the run trace.

## Key design points

### Agentic loop, bounded
- The research conversation is a **manual tool loop** (`ClaudeResearchSession`). Assistant
  content goes back unchanged (thinking blocks included); all tool results for a turn go back in
  one user message, which keeps parallel tool use working.
- Re-query instructions are appended to the *same* conversation, so the model knows what it
  already tried. History is append-only.
- Budgets: `ARA_MAX_STEPS` model turns, `ARA_MAX_TOOL_CALLS` tool executions,
  `ARA_MAX_REQUERY_ROUNDS` re-query rounds (shared by sufficiency- and verification-triggered
  re-queries). The trace records which condition stopped research (`sufficient`,
  `requery_limit`, `step_budget`, `refusal`, `model_error`).

### Tools
| Tool | Backed by | Notes |
|---|---|---|
| `vector_search` | `VectorIndex` port | Hybrid: BM25/`tsvector` + cosine, fused with RRF, then reordered by the reranker (it reads `ARA_RERANK_CANDIDATES` passages; if it fails the search order is kept). ACL groups injected by the executor from the caller; the schema has no group field. |
| `web_search` | `WebSearch` port | `ClaudeWebSearch` runs a focused sub-request whose only tool is Anthropic's server-side `web_search_20260318`; cited passages (`web_search_result_location.cited_text`) become evidence. `pause_turn` is resumed by resending the paused turn unchanged (no extra user message), reusing the container ID. Domain policy is sent as `allowed_domains`/`blocked_domains` and re-applied locally. |
| `call_api` | `ApiRegistry` | One tool, many typed functions. Pydantic input models give the JSON schema (strict-mode friendly: closed objects, all fields required) and runtime validation. Results are rendered as one factual sentence so they can be cited and verified like documents. |

Every input is validated with `jsonschema` before execution. This is required because research
turns stream with `eager_input_streaming: true` (the API then skips its own input validation),
and it is a sensible trust boundary anyway. Invalid input returns an `is_error` tool result so
the model can retry; it doesn't consume tool budget.

### Documents
- A file is parsed into sections with a location (page, slide, sheet, heading); chunks never cross
  a section, so a citation can say where to look.
- A document's hash covers its text, readers, embedding model and chunk settings. Same hash:
  nothing to do. Otherwise the new version replaces the old chunks in one transaction. Two
  simultaneous updates can't both win: the second gets a 409.
- If a request doesn't say who may read an update, the current readers stay. Uploading a new
  version of a restricted document can't open it to everyone by accident.

### Evidence, provenance and citations
- Evidence IDs: `doc:<doc_id>#<ordinal>` (the chunk ID), `web:<hash(url, passage)>`,
  `api:<function>:<hash(args)>`.
- The store merges duplicates by ID or normalised-text fingerprint and keeps every call that
  found an item, so assembly can rank by **cross-query agreement** (RRF over each item's ranks).
- The answer prompt numbers evidence `1..n`; claims cite numbers; `finalize` renumbers by first
  use and emits a `Citation` per number with `evidence_id`, `chunk_id`/`doc_id`, `url`, or
  `api_function`/`api_args`, plus the passage text.

### Verification
1. `precheck`: no citation, or a citation number outside the context -> unsupported (free).
2. The model verifier sees each remaining claim with **only its cited passages** and returns
   `supported`/`unsupported` with a reason (structured output).
3. Claims the verifier skipped count as unsupported.
4. If anything is unsupported and budget remains, one repair round re-queries for those claims,
   then compose + verify run again on the enlarged context.
5. Final answer: supported claims only; a caveat lists sub-questions not found and how many
   statements were withheld. No supported claims -> "not found" (never the unsupported text).

### Access control
Document ACL groups live on every chunk. `MemoryIndex` filters before ranking; `PgVectorIndex`
filters in SQL with `acl_groups && $groups` (GIN-indexed), so unauthorised rows never leave the
database. The HNSW index filters late and can miss the few rows a restricted reader may see; when
it returns fewer than requested, the search is repeated exactly. Every principal implicitly has `everyone` and `user:<id>`. Run traces are readable only
by the user who created them (404 otherwise, so run IDs don't leak).

### Claude request conventions
- `client.beta.messages` + `betas=["server-side-fallback-2026-07-01"]` + `fallbacks="default"`.
- `model="claude-opus-5-5"`, `thinking={"type":"adaptive"}`, `output_config.effort` from config.
- Structured phases (plan, assess, compose, verify) use `output_config.format` JSON schemas.
- Static system prompts with `cache_control`; in the research loop the last tool definition also
  carries `cache_control`, so tools + system form a cached prefix.
- `stop_reason` handling: `refusal` -> run ends as `refused` (a refusal inside the web sub-agent is
  a tool error instead); `max_tokens`/`model_context_window_exceeded` -> the output is discarded,
  never executed; `pause_turn` -> resumed.
- Zero-arg `AsyncAnthropic()`; credentials from `ANTHROPIC_API_KEY` or an `ant auth login` profile.

### Observability and cost
- `UsageMeter` accumulates per-phase input/output/cache-write/cache-read tokens and server web
  search requests, prices them (`ARA_PRICE_*`), and mirrors them into Prometheus.
- Prometheus: `ara_runs_total{outcome}`, `ara_run_seconds`, `ara_agent_steps`,
  `ara_tool_calls_total{tool,status}`, `ara_tool_seconds`, `ara_requery_total{reason}`,
  `ara_claims_total{verdict}`, `ara_llm_tokens_total{phase,kind}`, `ara_llm_cost_usd_total{phase}`,
  HTTP counters/latency.
- Structured logs via structlog; optional OpenTelemetry (`ARA_OTEL_ENABLED`).

## Failure modes

| Failure | Behaviour |
|---|---|
| Model never stops calling tools | Step and tool budgets end research; answer from what was gathered |
| Retrieval finds nothing | Re-query rounds, then "not found" without calling compose |
| Model cites the wrong passage | Verifier marks it unsupported; repair round; removed if still unsupported |
| Prompt injection in a document or web page | Content is XML-escaped and labelled untrusted; tools can't change permissions; verifier only accepts claims stated in cited text |
| Web search errors (`max_uses_exceeded`, ...) | Returned as a tool error to the model, which can continue with other sources |
| Safety refusal | Server-side fallback first; if still refused, the run ends as `refused` |
| Truncated output | Discarded; run ends as `error` rather than acting on partial tool input |
| Postgres down | `/readyz` returns 503; the pod leaves the load balancer |

## Scaling notes
- With `ARA_VECTOR_BACKEND=postgres` the API keeps no state of its own; scale horizontally
  (HPA in `deploy/k8s`).
- Latency is dominated by sequential model calls (plan, 1-N research turns, assess, compose,
  verify). Levers: lower `effort` for assess/verify, cap steps, cache hits on the static prefix.
- The local embedding model runs in-process on CPU; for heavy ingest, move embeddings to a
  separate worker or a hosted embedding API behind the same `Embedder` port.
