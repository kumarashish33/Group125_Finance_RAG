"""Pydantic schemas for Member 3 backend output and Member 4 UI integration."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


ChunkGrade = Literal["Relevant", "Irrelevant"]
ConfidenceLevel = Literal["High", "Medium", "Low"]
WorkflowStatus = Literal["answered", "insufficient_evidence"]
ClaimStatus = Literal["supported", "partially_supported", "unsupported"]


class RAGRequest(BaseModel):
    """Input payload for POST /ask."""

    question: str = Field(..., min_length=1, description="Original user question")
    top_k: Optional[int] = Field(default=None, ge=1, le=20, description="Passages to retrieve per round")
    max_retries: Optional[int] = Field(default=None, ge=1, le=3, description="Query rewrite retry limit (1-3)")
    upload_session_id: Optional[str] = Field(default=None, description="Optional session-scoped uploaded corpus")


class QueryRecord(BaseModel):
    """Record of an executed search query (original or rewritten)."""

    round: int = Field(..., ge=0)
    query: str
    is_rewrite: bool = False
    rewrite_reason: Optional[str] = None


class ChunkGradeRecord(BaseModel):
    """Grading decision for a single retrieved chunk."""

    round: int = Field(..., ge=0)
    chunk_id: str
    document_id: str
    filename: str
    page_number: Optional[int] = None
    score: float
    grade: ChunkGrade
    reason: str


class StateTransitionRecord(BaseModel):
    """Auditable state transition in the self-corrective workflow."""

    from_state: str
    to_state: str
    round: int = Field(..., ge=0)
    timestamp_ms: float
    detail: str


class ClaimVerificationRecord(BaseModel):
    """Verification result for an individual factual claim in the draft answer."""

    claim: str
    status: ClaimStatus
    reason: str
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    checked_figures: list[str] = Field(default_factory=list)
    checked_units: list[str] = Field(default_factory=list)
    checked_periods: list[str] = Field(default_factory=list)
    checked_entities: list[str] = Field(default_factory=list)


class VerificationOutcome(BaseModel):
    """Overall verification result across all claims in the generated answer."""

    passed: bool
    claims: list[ClaimVerificationRecord] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    summary: str


class Citation(BaseModel):
    """Source citation for a verified answer."""

    document_id: str
    filename: str
    document_title: str = ""
    page_number: Optional[int] = None
    chunk_id: str
    source_url: str = ""
    score: float
    excerpt: str


class AuditLog(BaseModel):
    """Complete execution trace for UI inspection and evaluation."""

    original_query: str
    queries: list[QueryRecord] = Field(default_factory=list)
    chunk_grades: list[ChunkGradeRecord] = Field(default_factory=list)
    retries_used: int = Field(..., ge=0)
    max_retries: int = Field(..., ge=1, le=3)
    state_transitions: list[StateTransitionRecord] = Field(default_factory=list)
    verification: VerificationOutcome
    latency_ms: float = Field(..., ge=0.0)
    model_info: dict[str, str] = Field(default_factory=dict)


class RAGResponse(BaseModel):
    """Structured response returned to Member 4's UI."""

    question: str
    status: WorkflowStatus
    answer: str
    confidence: ConfidenceLevel
    confidence_rationale: str
    citations: list[Citation] = Field(default_factory=list)
    audit_log: AuditLog
