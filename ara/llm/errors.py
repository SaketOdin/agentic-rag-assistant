"""Provider-neutral errors raised by model and web adapters."""

from __future__ import annotations


class ModelError(RuntimeError):
    """The model call failed or returned something unusable."""


class ModelRefusal(ModelError):
    """``stop_reason == "refusal"`` - a safety classifier declined (after any fallback)."""

    def __init__(self, category: str | None = None) -> None:
        super().__init__(f"model declined the request (category={category})")
        self.category = category


class ModelTruncated(ModelError):
    """``stop_reason`` was ``max_tokens`` / ``model_context_window_exceeded``; the output is
    incomplete and must not be used (in particular, truncated tool inputs are never run)."""


class WebSearchError(RuntimeError):
    """The server-side web search tool returned only error results."""
