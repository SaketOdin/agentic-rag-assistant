"""Composition root: the only place that knows which adapter implements which port."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ara.accounting import Pricing
from ara.adapters.api_registry import ApiRegistry, FakeBackend, build_sample_registry
from ara.adapters.embeddings import FastEmbedEmbedder, HashingEmbedder
from ara.adapters.memory_index import MemoryIndex
from ara.adapters.pgvector_index import PgVectorIndex
from ara.adapters.run_store import MemoryRunStore
from ara.adapters.web_search import ClaudeWebSearch, DomainPolicy, FakeWebSearch
from ara.agent.orchestrator import AgentOrchestrator, Budgets
from ara.agent.tools import build_tool_specs
from ara.config import Settings
from ara.ingest import IngestionService
from ara.llm.claude import ClaudeReasoningModel
from ara.llm.fake import HeuristicFakeModel
from ara.ports import Embedder, ReasoningModel, RunStore, VectorIndex, WebSearch

ROOT = Path(__file__).resolve().parents[1]


def _path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() or path.exists() else ROOT / path


@dataclass
class Container:
    settings: Settings
    index: VectorIndex
    embedder: Embedder
    web: WebSearch
    registry: ApiRegistry
    model: ReasoningModel
    runs: RunStore
    ingestion: IngestionService
    agent: AgentOrchestrator

    async def start(self) -> None:
        await self.index.start()

    async def close(self) -> None:
        await self.index.close()


def build_container(
    settings: Settings,
    *,
    model: ReasoningModel | None = None,
    web: WebSearch | None = None,
) -> Container:
    embedder: Embedder = (
        FastEmbedEmbedder(settings.embedding_model, settings.embedding_dim)
        if settings.embedding_provider == "fastembed"
        else HashingEmbedder(settings.embedding_dim)
    )
    index: VectorIndex = (
        PgVectorIndex(settings.database_url, settings.embedding_dim, settings.rrf_k)
        if settings.vector_backend == "postgres"
        else MemoryIndex(settings.rrf_k)
    )
    registry = build_sample_registry(FakeBackend.from_file(_path(settings.api_fixtures_path)))
    policy = DomainPolicy(settings.allowed_domains(), settings.blocked_domains())

    if web is None:
        web = (
            ClaudeWebSearch(settings.claude_model, settings.claude_effort, settings.claude_max_tokens,
                            settings.web_max_uses, policy, fallbacks=settings.claude_fallbacks)
            if settings.web_provider == "claude"
            else FakeWebSearch.from_file(_path(settings.web_fixtures_path), policy)
        )
    if model is None:
        model = (
            ClaudeReasoningModel(
                settings.claude_model, settings.claude_effort, settings.claude_max_tokens,
                settings.claude_research_max_tokens, registry.describe(),
                fallbacks=settings.claude_fallbacks,
                eager_input_streaming=settings.claude_eager_input_streaming,
            )
            if settings.llm_provider == "claude"
            else HeuristicFakeModel()
        )

    runs = MemoryRunStore(settings.run_store_max_runs)
    pricing = Pricing(settings.price_input_per_mtok, settings.price_output_per_mtok,
                      settings.price_cache_write_per_mtok, settings.price_cache_read_per_mtok,
                      settings.price_web_search_per_1k)
    budgets = Budgets(
        max_steps=settings.max_steps, max_tool_calls=settings.max_tool_calls,
        max_requery_rounds=settings.max_requery_rounds, search_top_k=settings.search_top_k,
        web_max_results=settings.web_max_results, context_max_items=settings.context_max_items,
        context_max_per_doc=settings.context_max_per_doc, rrf_k=settings.rrf_k,
    )
    agent = AgentOrchestrator(model, index, embedder, web, registry, build_tool_specs(registry),
                              runs, pricing, budgets)
    return Container(
        settings=settings, index=index, embedder=embedder, web=web, registry=registry, model=model,
        runs=runs,
        ingestion=IngestionService(index, embedder, settings.chunk_words, settings.chunk_overlap_words),
        agent=agent,
    )
