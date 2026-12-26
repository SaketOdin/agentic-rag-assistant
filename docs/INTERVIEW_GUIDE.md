# Interview guide: questions you should be able to answer about this project

Read `ARCHITECTURE.md` and the ADRs first. Each answer points at the code, so you can show it.

## Agentic RAG fundamentals

**Q: What makes this "agentic" rather than a normal RAG pipeline?** (`ara/agent/orchestrator.py`)
The model chooses which tools to call, with what queries, and when to chain them, inside a
research loop. Code decides the phases and the limits: plan -> research -> sufficiency check ->
optional re-query -> answer -> verify -> optional repair. A fixed pipeline (my
`enterprise-rag-platform` repo) runs the same retrieve/generate steps for every question.

**Q: Why not let the agent run fully autonomously?** (ADR 0001)
Unbounded loops cost money, add latency, and are hard to test. Keeping budgets, permissions,
stop conditions and verification in code makes them deterministic and unit-testable, and lets
the same orchestrator run under a scripted model in CI.

**Q: How does query decomposition work?** (`ara/llm/claude.py::plan`, `ara/llm/prompts.py`)
A structured-output call returns self-contained sub-questions, one per fact or hop, with
pronouns resolved and suggested tools. The research prompt lists them; the sufficiency check
and the composer work per sub-question, so "not found" can be reported for one part of a
question while the other part is answered.

**Q: What are your stop conditions?**
Step budget (model turns), tool-call budget, re-query round cap, and a sufficiency check
before answering. The trace records which one ended research.

**Q: How does re-querying work?**
If the sufficiency check says some sub-questions lack direct evidence, the orchestrator appends
an instruction to the *same* research conversation listing what's missing and suggested queries.
The model sees what it already tried. Verification failures trigger the same mechanism for the
unsupported claims. Both share `ARA_MAX_REQUERY_ROUNDS`.

## Tools and Claude API details

**Q: Walk me through the tool loop.** (`ClaudeResearchSession.next_turn`)
Stream a turn with the tools; get the final message; check `stop_reason` (refusal -> stop;
max_tokens -> discard, never run truncated tool input); append the assistant content
*unchanged*, including thinking blocks; run all tool calls concurrently; send all results back
in one user message; repeat.

**Q: Why validate tool inputs yourself if you use `strict: true`?** (`ara/agent/tools.py`)
Research turns stream with `eager_input_streaming: true`, which turns off the API's own input
validation so large inputs stream immediately. The executor validates every input with
`jsonschema` before running it. Invalid input becomes an `is_error` tool result the model can
fix. It's also the right trust boundary in general.

**Q: How do you handle `pause_turn`?** (`ara/adapters/web_search.py`)
The server-side web search runs its own loop; if it hits its iteration limit the response stops
with `pause_turn`. We append that response unchanged as an assistant message and send the request
again (reusing the container ID) without adding a user message, so the server resumes. Resumes are capped.

**Q: Why is web search a sub-request instead of a server tool in the main loop?** (ADR 0002)
It keeps the research loop's history simple, gives one `WebSearch` port with a fake for tests,
and turns cited web passages into the same `Evidence` type as documents. The cost is one extra
call per search.

**Q: What does prompt caching cover?**
The static system prompts, and in the research loop the tool definitions too (`cache_control` on
the last tool). Nothing per-request is in the system prompt. Cache reads show up in
`usage.by_phase[*].cache_read_input_tokens` in the trace.

**Q: What happens on a safety refusal?**
The request carries `fallbacks="default"` with the server-side fallback beta, so the API retries
on a fallback model inside the same call. If the final `stop_reason` is still `refusal`, the run
ends with outcome `refused`. A refusal inside the web sub-agent becomes a tool error instead.

## Evidence, citations, verification

**Q: How do citations map back to sources?** (`ara/agent/verification.py::finalize`)
Evidence IDs are stable (`doc:<chunk_id>`, `web:<hash>`, `api:<fn>:<hash>`). The answer prompt
numbers evidence 1..n; claims cite numbers; `finalize` renumbers by first use and returns a
`Citation` with the chunk/doc ID, URL, or API function and arguments, plus the passage.

**Q: How do you merge results from different tools?** (`ara/agent/evidence.py`)
Dedupe by ID or normalised-text fingerprint, keeping every call that found an item. Rank with
Reciprocal Rank Fusion over each item's ranks (items found by several queries rise), cap
chunks per document, and keep at least one slot per source type.

**Q: How does verification work and why two layers?** (ADR 0003)
A free deterministic pre-check rejects uncited claims or citations to non-existent evidence.
Then the model checks each remaining claim against only its cited passages. Unsupported claims
get one repair round, then are removed, and the answer says how many were withheld.

**Q: Isn't it circular for the model to verify itself?**
Partly. So the eval computes faithfulness independently with a lexical support check, and the
pre-check needs no model. A stronger option is a different model or an NLI classifier as verifier.

## Security

**Q: How is access control enforced?** (ADR 0004, `ara/adapters/pgvector_index.py`)
ACL groups on every chunk; the executor injects the caller's groups; pgvector filters in SQL with
`acl_groups && $groups`. The model can't change whose permissions a search uses because the tool
schema has no such field.

**Q: Prompt injection from documents or web pages?**
Retrieved text is XML-escaped and labelled untrusted; system prompts say never to follow it; tools
can't escalate permissions; the verifier only accepts claims stated in cited text; the web domain
policy blocks known-bad domains (the fixture spam page contains an injection attempt and is
blocked).

## Evaluation and operations

**Q: How do you evaluate an agent?** (`evals/`)
21 labelled questions: single-hop, multi-hop, needs-web, needs-API, unanswerable (including an
ACL-denied one). Metrics: answer correctness, citation precision/recall against gold sources,
faithfulness, refusal accuracy. CI runs it with a deterministic fake model as a pipeline
regression gate; `--live` measures the real model.

**Q: Your offline scores are perfect. Is that meaningful?**
Only as a pipeline check. The fake model is rule-based and the questions are worded so it can
handle them. It proves routing, ACLs, assembly, citations, verification and abstention work
together. Real quality needs the live run, which hasn't been done yet; the README says so.

**Q: Is a reranker worth it?** (`evals/retrieval_eval.py`)
Measured with real local models: the right passage came first for 54% of the questions without it
and 88% with it. It reads 20 candidates per search on the CPU and needs no API. Small sample, so
the README says to measure again on your own documents.

**Q: What happens when a document is updated?** (`ara/ingest.py`)
A hash of text, readers and embedding settings decides: same hash, skipped; otherwise the new
version replaces all chunks in one transaction, with a version check so that two updates at once
can't mix. Readers are kept unless the request changes them.

**Q: How do you track cost?** (`ara/accounting.py`)
`UsageMeter` records tokens per phase, including cache writes/reads and server web searches,
prices them from config, stores the summary in the trace and exports Prometheus counters.

**Q: What would you build next?**
OCR for scanned pages; background ingestion for very large files; per-phase model/effort settings
(cheaper verify/assess); streaming the final answer text; an NLI-based verifier; a live eval in a nightly job
with a cost cap.
