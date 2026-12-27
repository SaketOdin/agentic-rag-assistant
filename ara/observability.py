"""Structured logging, Prometheus metrics and optional OpenTelemetry tracing."""

from __future__ import annotations

import logging
from typing import Any

import structlog
from prometheus_client import Counter, Histogram

HTTP_REQUESTS = Counter("ara_http_requests_total", "HTTP requests", ["route", "method", "status"])
HTTP_LATENCY = Histogram(
    "ara_http_request_seconds", "HTTP request latency", ["route"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
)
RUNS = Counter("ara_runs_total", "Agent runs by outcome", ["outcome"])
RUN_LATENCY = Histogram(
    "ara_run_seconds", "End-to-end agent run latency", buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 40, 90, 180)
)
AGENT_STEPS = Histogram(
    "ara_agent_steps", "Research-loop model turns per run", buckets=(1, 2, 3, 4, 5, 6, 8, 10, 15)
)
TOOL_CALLS = Counter("ara_tool_calls_total", "Tool calls", ["tool", "status"])
TOOL_LATENCY = Histogram("ara_tool_seconds", "Tool latency", ["tool"])
REQUERIES = Counter("ara_requery_total", "Re-query rounds", ["reason"])
CLAIMS = Counter("ara_claims_total", "Verified claims by verdict", ["verdict"])
LLM_TOKENS = Counter("ara_llm_tokens_total", "LLM tokens", ["phase", "kind"])
LLM_COST = Counter("ara_llm_cost_usd_total", "Estimated LLM spend in USD", ["phase"])
INGESTED_CHUNKS = Counter("ara_chunks_indexed_total", "Chunks written to the index")
INGESTED_DOCUMENTS = Counter("ara_documents_total", "Documents received", ["status"])
RERANK_FAILURES = Counter("ara_rerank_failures_total", "Searches that kept their order: reranker failed")
FEEDBACK = Counter("ara_feedback_total", "Answers rated by their readers", ["helpful"])


def configure_logging(env: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if env == "prod"
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ]
    )


def configure_tracing(app: Any, service_name: str, endpoint: str) -> None:
    """Export traces over OTLP. Requires the ``otel`` extra."""
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app)
