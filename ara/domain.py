"""Domain model: documents, evidence with provenance, plans, claims, verdicts and run traces.

Pure data, no I/O. Everything the API returns or the trace stores is defined here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

EVERYONE = "everyone"

SourceType = Literal["doc", "web", "api"]
ToolName = Literal["vector_search", "web_search", "call_api"]
Verdict = Literal["supported", "unsupported"]
Outcome = Literal["answered", "partial", "not_found", "refused", "error"]


@dataclass(frozen=True)
class Principal:
    """The caller. ``groups`` drive document-level ACL filtering."""

    user_id: str
    groups: frozenset[str] = field(default_factory=frozenset)

    @property
    def effective_groups(self) -> frozenset[str]:
        return self.groups | {EVERYONE, f"user:{self.user_id}"}


# --------------------------------------------------------------------------- corpus


class TextSection(BaseModel):
    text: str
    location: str = ""  # where in the file, e.g. "page 3"; shown in citations


class Document(BaseModel):
    id: str
    title: str
    text: str
    source: str = ""
    # None: not stated. A new document is then for everyone, an update keeps its readers.
    acl_groups: list[str] | None = None
    sections: list[TextSection] = Field(default_factory=list)  # empty: chunk ``text`` as a whole


class DocumentInfo(BaseModel):
    """What is stored about a document besides its chunks."""

    id: str
    title: str
    source: str = ""
    acl_groups: list[str]
    content_hash: str = Field(default="", exclude=True)
    version: int = 1
    chunks: int = 0
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class IngestResult(BaseModel):
    document: DocumentInfo
    status: Literal["created", "updated", "unchanged"]


class DocumentConflict(RuntimeError):
    """Someone else changed the document while this version was being prepared."""

    def __init__(self, doc_id: str) -> None:
        super().__init__(f"document {doc_id!r} was changed at the same time; please send it again")


class Chunk(BaseModel):
    id: str  # "<doc_id>#<ordinal>"
    doc_id: str
    title: str
    source: str
    location: str = ""
    ordinal: int
    text: str
    acl_groups: list[str]
    embedding: list[float] | None = None


# --------------------------------------------------------------------------- tool I/O


class ToolCall(BaseModel):
    id: str
    name: str
    input: dict[str, Any]


class ToolResult(BaseModel):
    call_id: str
    content: str
    is_error: bool = False


class ToolSpec(BaseModel):
    name: ToolName
    description: str
    input_schema: dict[str, Any]


class ModelTurn(BaseModel):
    """One assistant turn of the research loop, in provider-neutral form."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    paused: bool = False  # server-side loop paused (pause_turn); call again to resume


class WebResult(BaseModel):
    url: str
    title: str
    snippet: str
    page_age: str | None = None


class Evidence(BaseModel):
    """A retrieved passage plus where it came from (provenance)."""

    id: str  # stable: "doc:<chunk_id>" | "web:<hash>" | "api:<function>:<hash>"
    source_type: SourceType
    title: str
    text: str
    score: float  # 0..1, relative to the best hit of the tool call that found it
    rank: int  # 1-based rank inside that tool call
    chunk_id: str | None = None
    doc_id: str | None = None
    location: str = ""
    url: str | None = None
    api_function: str | None = None
    api_args: dict[str, Any] | None = None
    retrieved_by: list[str] = Field(default_factory=list)  # tool call ids
    ranks: list[int] = Field(default_factory=list)  # rank in each retrieving call
    fused_score: float = 0.0

    @property
    def where(self) -> str:
        """Where a reader can find the passage."""
        chunk = f"{self.chunk_id}, {self.location}" if self.location else self.chunk_id
        return self.url or chunk or self.api_function or ""

    @property
    def source_key(self) -> str:
        """Coarse source identity used for citation precision/recall in evals."""
        if self.source_type == "doc":
            return f"doc:{self.doc_id}"
        if self.source_type == "api":
            return f"api:{self.api_function}"
        from urllib.parse import urlparse

        return f"web:{urlparse(self.url or '').hostname or ''}"


class NumberedEvidence(BaseModel):
    n: int
    evidence: Evidence


# --------------------------------------------------------------------------- reasoning


class SubQuestion(BaseModel):
    id: str
    question: str
    tools: list[ToolName] = Field(default_factory=list)


class Plan(BaseModel):
    sub_questions: list[SubQuestion]
    rationale: str = ""


class Sufficiency(BaseModel):
    sufficient: bool
    missing: list[str] = Field(default_factory=list)  # sub-question ids
    follow_up_queries: list[str] = Field(default_factory=list)
    reason: str = ""


class RequeryInstruction(BaseModel):
    reason: Literal["insufficient_evidence", "unsupported_claims"]
    queries: list[str] = Field(default_factory=list)
    claims: list[str] = Field(default_factory=list)
    missing_sub_questions: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    text: str
    citations: list[int] = Field(default_factory=list)


class DraftAnswer(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    not_found: list[str] = Field(default_factory=list)  # sub-questions it couldn't answer


class ClaimVerdict(BaseModel):
    claim_index: int
    verdict: Verdict
    reason: str = ""
    checked_by: Literal["precheck", "model"] = "model"


class Citation(BaseModel):
    n: int
    evidence_id: str
    source_type: SourceType
    title: str
    snippet: str
    chunk_id: str | None = None
    doc_id: str | None = None
    location: str = ""
    url: str | None = None
    api_function: str | None = None
    api_args: dict[str, Any] | None = None


class FinalAnswer(BaseModel):
    text: str
    outcome: Outcome
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    unverified_count: int = 0
    not_found: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- tracing


class TraceEvent(BaseModel):
    seq: int
    type: str
    at_ms: int
    data: dict[str, Any] = Field(default_factory=dict)


class ToolCallRecord(BaseModel):
    call_id: str
    name: str
    input: dict[str, Any]
    status: Literal["ok", "error", "rejected"]
    evidence_ids: list[str] = Field(default_factory=list)
    latency_ms: int = 0
    error: str | None = None


class UsageSummary(BaseModel):
    by_phase: dict[str, dict[str, int]] = Field(default_factory=dict)
    total: dict[str, int] = Field(default_factory=dict)
    cost_usd: float = 0.0


class Feedback(BaseModel):
    helpful: bool
    comment: str = Field(default="", max_length=2000)


class RunTrace(BaseModel):
    run_id: str
    user_id: str
    groups: list[str]
    question: str
    model: str
    created_at: float = Field(default_factory=time.time)
    status: Literal["running", "done"] = "running"
    plan: Plan | None = None
    events: list[TraceEvent] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)
    context_ids: list[str] = Field(default_factory=list)
    verdicts: list[ClaimVerdict] = Field(default_factory=list)
    steps_used: int = 0
    requery_rounds: int = 0
    stop_reason: str = ""
    usage: UsageSummary = Field(default_factory=UsageSummary)
    final: FinalAnswer | None = None
    duration_ms: int = 0
    feedback: Feedback | None = None
