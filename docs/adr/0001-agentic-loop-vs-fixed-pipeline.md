# ADR 0001: A bounded agentic loop instead of a fixed RAG pipeline

**Status:** Accepted

## Context
A fixed pipeline (retrieve -> rerank -> generate, as in `enterprise-rag-platform`) runs the same
steps for every question. It struggles with questions that need several sources (docs, web,
internal APIs), several hops ("who owns X, and what is their email?"), or a second attempt
when the first search comes back weak.

## Options
1. Fixed pipeline with more retrievers bolted on and a router in front.
2. Fully autonomous agent: the model controls everything, including when to stop.
3. Hybrid: code owns the phases (plan, research, sufficiency, answer, verify) and the budgets;
   the model owns tool selection inside the research phase.

## Decision
Option 3.

## Consequences
* (+) The model adapts per question: picks tools, rewrites queries, chains lookups.
* (+) Budgets, ACLs, stop conditions and verification are deterministic code with unit tests
  (`tests/test_orchestrator.py`), and the same code runs under a scripted model in CI.
* (+) Every run produces a trace of decisions, which a fixed pipeline doesn't need but an agent does.
* (-) More model calls per question (plan, 1-N research turns, assess, compose, verify): higher
  latency and cost than one generate call. Mitigated by prompt caching, effort settings and caps.
* (-) Non-deterministic paths; we rely on traces and the eval set to catch regressions.
