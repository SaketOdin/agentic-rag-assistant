"""Typed configuration loaded from ``ARA_``-prefixed environment variables (12-factor)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ara.domain import Principal

Effort = Literal["low", "medium", "high", "xhigh", "max"]


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="ARA_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    service_name: str = "agentic-rag-assistant"

    # --- Reasoning model. "fake" is a deterministic rule-based stand-in (CI, offline demos).
    llm_provider: Literal["claude", "fake"] = "fake"
    claude_model: str = "claude-opus-5-5"
    claude_effort: Effort = "medium"
    claude_max_tokens: int = 16000  # non-streaming structured calls
    claude_research_max_tokens: int = 32000  # streamed tool-loop turns
    claude_fallbacks: bool = True  # server-side refusal fallback (beta)
    claude_eager_input_streaming: bool = True

    # --- Web search. "claude" delegates to Anthropic's server-side web search tool.
    web_provider: Literal["claude", "fake"] = "fake"
    web_allowed_domains: str = ""  # comma-separated; mutually exclusive with blocked
    web_blocked_domains: str = ""
    web_max_uses: int = 3
    web_max_results: int = 5
    web_fixtures_path: str = "data/web_fixtures.json"

    # --- Internal API registry (sample directory + ticket backend)
    api_fixtures_path: str = "data/api_fixtures.json"

    # --- Embeddings & index
    embedding_provider: Literal["fastembed", "hashing"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    vector_backend: Literal["memory", "postgres"] = "memory"
    database_url: str = "postgresql://ara:ara@localhost:5432/ara"
    chunk_words: int = 120
    chunk_overlap_words: int = 20
    rrf_k: int = 60
    max_upload_mb: int = 25

    # --- Reranking. "local" runs a small cross-encoder on the CPU, "voyage" calls Voyage AI,
    # "auto" is local next to real embeddings and none next to the offline hashing ones.
    reranker: Literal["auto", "none", "local", "voyage"] = "auto"
    rerank_model: str = ""  # empty: the provider's default below
    rerank_candidates: int = 20  # passages the reranker reads per search
    voyage_api_key: SecretStr | None = None

    # --- Agent loop budgets & stop conditions
    max_steps: int = 8  # model turns in the research loop, across all rounds
    max_tool_calls: int = 16
    max_requery_rounds: int = 2  # sufficiency- or verification-triggered re-queries
    search_top_k: int = 5
    context_max_items: int = 12
    context_max_per_doc: int = 3

    # --- Cost accounting (USD per million tokens; per 1k web searches). Defaults are
    # list prices for claude-opus-5-5 at the time of writing - verify before relying on them.
    price_input_per_mtok: float = 4.00
    price_output_per_mtok: float = 20.00
    price_cache_write_per_mtok: float = 5.00
    price_cache_read_per_mtok: float = 0.20
    price_web_search_per_1k: float = 10.00

    # --- Access control. "api_key:user_id:group1|group2" entries, comma-separated.
    # In production these come from an identity provider; see docs/ARCHITECTURE.md.
    api_keys: str = Field(
        default="dev-key:alice:employees|engineering|kb-admins,exec-key:carol:employees|exec"
    )
    ingest_group: str = "kb-admins"
    run_store_max_runs: int = 1000  # in-memory store
    run_retention_days: int = Field(default=90, ge=1)  # Postgres store

    otel_enabled: bool = False
    otel_endpoint: str = "http://localhost:4317"

    @model_validator(mode="after")
    def _check(self) -> Settings:
        if self.web_allowed_domains.strip() and self.web_blocked_domains.strip():
            raise ValueError("Set ARA_WEB_ALLOWED_DOMAINS or ARA_WEB_BLOCKED_DOMAINS, not both")
        if self.reranker == "voyage" and self.voyage_api_key is None:
            raise ValueError("ARA_RERANKER=voyage needs ARA_VOYAGE_API_KEY")
        if self.reranker == "auto":
            self.reranker = "local" if self.embedding_provider == "fastembed" else "none"
        return self

    def allowed_domains(self) -> list[str]:
        return _csv(self.web_allowed_domains)

    def blocked_domains(self) -> list[str]:
        return _csv(self.web_blocked_domains)

    def principals(self) -> dict[str, Principal]:
        out: dict[str, Principal] = {}
        for entry in _csv(self.api_keys):
            parts = entry.split(":")
            if len(parts) != 3:
                continue
            key, user, groups = parts
            out[key] = Principal(
                user_id=user, groups=frozenset(g for g in groups.split("|") if g)
            )
        return out


@lru_cache
def get_settings() -> Settings:
    return Settings()
