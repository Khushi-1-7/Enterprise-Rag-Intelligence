"""FastAPI service for Enterprise RAG Intelligence."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import QueryRequest, QueryResponse
from src.pipeline.rag_pipeline import EnterpriseRAGPipeline

pipeline: EnterpriseRAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = EnterpriseRAGPipeline()
    if pipeline.index.chunk_count == 0:
        data_root = ROOT / "data"
        if (data_root / "documents").exists():
            pipeline.build_index(data_root)
    yield


app = FastAPI(
    title="Enterprise RAG Intelligence",
    description="Secure multi-source RAG with RBAC, hybrid retrieval, and citations.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskBody(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    user_id: str = Field(..., min_length=1)


class ReindexResponse(BaseModel):
    chunks_indexed: int


@app.get("/health")
def health():
    count = pipeline.index.chunk_count if pipeline else 0
    return {"status": "ok", "indexed_chunks": count}


@app.get("/users/{user_id}/access")
def user_access(user_id: str):
    if not pipeline:
        raise HTTPException(503, "Pipeline not ready")
    return pipeline.explain_access(user_id)


@app.post("/ask", response_model=QueryResponse)
def ask(body: AskBody):
    if not pipeline:
        raise HTTPException(503, "Pipeline not ready")
    return pipeline.query(QueryRequest(query=body.query, user_id=body.user_id))


@app.post("/admin/reindex", response_model=ReindexResponse)
def reindex():
    if not pipeline:
        raise HTTPException(503, "Pipeline not ready")
    n = pipeline.build_index()
    return ReindexResponse(chunks_indexed=n)
