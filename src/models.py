from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    DOCUMENTS = "documents"
    STRUCTURED = "structured"
    LOGS = "logs"
    COMPLIANCE = "compliance"


class ChunkMetadata(BaseModel):
    source_id: str
    source_type: SourceType
    title: str
    department: str
    clearance: str
    file_path: str | None = None
    page: int | None = None
    row_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata


class RetrievalHit(BaseModel):
    chunk: DocumentChunk
    semantic_score: float
    lexical_score: float
    hybrid_score: float
    rank: int


class RouteDecision(BaseModel):
    primary_sources: list[SourceType]
    intent: str
    keywords: list[str]
    confidence: float


class Citation(BaseModel):
    source_id: str
    title: str
    source_type: SourceType
    excerpt: str
    file_path: str | None = None
    page: int | None = None
    confidence: float


class RetrievalTrace(BaseModel):
    route: RouteDecision
    candidates_considered: int
    candidates_after_rbac: int
    hits: list[RetrievalHit]
    blocked_by_policy: bool = False
    policy_message: str | None = None


class QueryRequest(BaseModel):
    query: str
    user_id: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float
    trace: RetrievalTrace
    grounded: bool
    denied: bool = False
    denial_reason: str | None = None
