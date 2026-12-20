"""Token and cost accounting per run and per phase (plan, research, web_search, ...)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ara.domain import UsageSummary
from ara.observability import LLM_COST, LLM_TOKENS


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    web_search_requests: int = 0
    calls: int = 0

    def add(self, other: TokenUsage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_creation_input_tokens += other.cache_creation_input_tokens
        self.cache_read_input_tokens += other.cache_read_input_tokens
        self.web_search_requests += other.web_search_requests
        self.calls += other.calls

    @classmethod
    def from_api(cls, usage: Any) -> TokenUsage:
        """Build from an Anthropic ``usage`` object; missing/None fields count as zero."""
        server = getattr(usage, "server_tool_use", None)
        return cls(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            web_search_requests=(getattr(server, "web_search_requests", 0) or 0) if server else 0,
            calls=1,
        )


@dataclass(frozen=True)
class Pricing:
    input_per_mtok: float
    output_per_mtok: float
    cache_write_per_mtok: float
    cache_read_per_mtok: float
    web_search_per_1k: float

    def cost(self, u: TokenUsage) -> float:
        return (
            u.input_tokens * self.input_per_mtok
            + u.output_tokens * self.output_per_mtok
            + u.cache_creation_input_tokens * self.cache_write_per_mtok
            + u.cache_read_input_tokens * self.cache_read_per_mtok
        ) / 1_000_000 + u.web_search_requests * self.web_search_per_1k / 1000


class UsageMeter:
    """Accumulates usage for one run, by phase, and mirrors it into Prometheus."""

    def __init__(self, pricing: Pricing) -> None:
        self._pricing = pricing
        self._phases: dict[str, TokenUsage] = {}

    def record(self, phase: str, usage: TokenUsage) -> None:
        self._phases.setdefault(phase, TokenUsage()).add(usage)
        for kind in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                     "cache_read_input_tokens"):
            value = getattr(usage, kind)
            if value:
                LLM_TOKENS.labels(phase=phase, kind=kind).inc(value)
        cost = self._pricing.cost(usage)
        if cost:
            LLM_COST.labels(phase=phase).inc(cost)

    def total(self) -> TokenUsage:
        t = TokenUsage()
        for u in self._phases.values():
            t.add(u)
        return t

    def summary(self) -> UsageSummary:
        return UsageSummary(
            by_phase={k: asdict(v) for k, v in self._phases.items()},
            total=asdict(self.total()),
            cost_usd=round(self._pricing.cost(self.total()), 6),
        )
