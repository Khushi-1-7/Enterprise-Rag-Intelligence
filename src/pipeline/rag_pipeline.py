from __future__ import annotations

from pathlib import Path

from src.config import settings
from src.generation.answer_generator import AnswerGenerator
from src.ingestion.loaders import ingest_all
from src.models import QueryRequest, QueryResponse, RetrievalTrace
from src.retrieval.embeddings import EmbeddingService
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.index_store import IndexStore
from src.routing.query_router import QueryRouter
from src.security.rbac import RBACEnforcer


class EnterpriseRAGPipeline:
    """End-to-end secure enterprise RAG orchestration."""

    def __init__(self) -> None:
        self.rbac = RBACEnforcer()
        self.router = QueryRouter()
        self.index = IndexStore()
        self.embedder = EmbeddingService()
        self.retriever = HybridRetriever(
            index=self.index,
            embedder=self.embedder,
            rbac=self.rbac,
        )
        self.generator = AnswerGenerator()

    def build_index(self, data_root: Path | None = None) -> int:
        root = data_root or settings.data_root
        chunks = ingest_all(root)
        if not chunks:
            return 0
        self.index.clear()
        texts = [c.text for c in chunks]
        batch_size = 64
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            all_embeddings.extend(self.embedder.embed_texts(batch))
        self.index.upsert_chunks(chunks, all_embeddings)
        return len(chunks)

    def query(self, request: QueryRequest) -> QueryResponse:
        blocked = self.rbac.is_sensitive_query_blocked(request.query)
        if blocked:
            route = self.router.route(request.query)
            trace = RetrievalTrace(
                route=route,
                candidates_considered=0,
                candidates_after_rbac=0,
                hits=[],
                blocked_by_policy=True,
                policy_message=blocked,
            )
            return QueryResponse(
                answer="Request denied for security reasons.",
                citations=[],
                confidence=0.0,
                trace=trace,
                grounded=False,
                denied=True,
                denial_reason=blocked,
            )

        user = self.rbac.get_user(request.user_id)
        if not user:
            route = self.router.route(request.query)
            trace = RetrievalTrace(
                route=route,
                candidates_considered=0,
                candidates_after_rbac=0,
                hits=[],
                blocked_by_policy=True,
                policy_message="Unknown user",
            )
            return QueryResponse(
                answer="Access denied: unrecognized user identity.",
                citations=[],
                confidence=0.0,
                trace=trace,
                grounded=False,
                denied=True,
                denial_reason="Unknown user",
            )

        route = self.router.route(request.query)
        hits, considered, after_rbac = self.retriever.retrieve(
            request.query,
            request.user_id,
            route,
        )

        trace = RetrievalTrace(
            route=route,
            candidates_considered=considered,
            candidates_after_rbac=after_rbac,
            hits=hits,
        )

        if not hits and settings.deny_on_empty_retrieval:
            return QueryResponse(
                answer=(
                    "No authorized records matched your query at your clearance level. "
                    "Try rephrasing or contact your administrator for access."
                ),
                citations=[],
                confidence=0.0,
                trace=trace,
                grounded=False,
                denied=False,
            )

        answer, citations, confidence, grounded = self.generator.generate(
            request.query, hits
        )

        if confidence < settings.min_confidence:
            return QueryResponse(
                answer=(
                    "No sufficiently relevant authorized records were found for your query. "
                    "You may lack clearance or department access for this topic."
                ),
                citations=[],
                confidence=confidence,
                trace=trace,
                grounded=False,
            )

        return QueryResponse(
            answer=answer,
            citations=citations,
            confidence=confidence,
            trace=trace,
            grounded=grounded,
        )

    def explain_access(self, user_id: str) -> dict:
        return self.rbac.describe_access(user_id)
