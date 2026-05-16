from __future__ import annotations

from rank_bm25 import BM25Okapi

from src.config import settings
from src.models import DocumentChunk, RetrievalHit, RouteDecision, SourceType
from src.retrieval.embeddings import EmbeddingService
from src.retrieval.index_store import IndexStore
from src.security.rbac import RBACEnforcer


class HybridRetriever:
    """Semantic + lexical hybrid search with RBAC post-filtering."""

    def __init__(
        self,
        index: IndexStore | None = None,
        embedder: EmbeddingService | None = None,
        rbac: RBACEnforcer | None = None,
    ) -> None:
        self.index = index or IndexStore()
        self.embedder = embedder or EmbeddingService()
        self.rbac = rbac or RBACEnforcer()
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []

    def _ensure_bm25(self) -> None:
        corpus, ids = self.index.get_corpus_and_ids()
        if not corpus:
            self._bm25 = None
            self._bm25_ids = []
            return
        tokenized = [doc.lower().split() for doc in corpus]
        self._bm25 = BM25Okapi(tokenized)
        self._bm25_ids = ids

    def retrieve(
        self,
        query: str,
        user_id: str,
        route: RouteDecision,
    ) -> tuple[list[RetrievalHit], int, int]:
        if self.index.chunk_count == 0:
            return [], 0, 0

        self._ensure_bm25()
        source_filter = route.primary_sources
        query_emb = self.embedder.embed_query(query)
        semantic_hits = self.index.semantic_search(
            query_emb,
            top_k=settings.top_k * 3,
            source_filter=source_filter,
        )

        lexical_scores: dict[str, float] = {}
        if self._bm25 and self._bm25_ids:
            tokens = query.lower().split()
            scores = self._bm25.get_scores(tokens)
            max_score = max(scores) if len(scores) else 1.0
            max_score = max_score or 1.0
            for cid, raw in zip(self._bm25_ids, scores):
                lexical_scores[cid] = float(raw) / float(max_score)

        alpha = settings.hybrid_alpha
        combined: dict[str, tuple[float, float, float]] = {}
        for cid, sem in semantic_hits:
            lex = lexical_scores.get(cid, 0.0)
            hybrid = alpha * sem + (1 - alpha) * lex
            combined[cid] = (sem, lex, hybrid)

        for cid, lex in lexical_scores.items():
            if cid not in combined and lex > 0.1:
                combined[cid] = (0.0, lex, (1 - alpha) * lex)

        ranked = sorted(combined.items(), key=lambda x: x[1][2], reverse=True)
        candidates_considered = len(ranked)

        hits: list[RetrievalHit] = []
        rank = 0
        for cid, (sem, lex, hybrid) in ranked:
            chunk = self.index.get_chunk(cid)
            if not chunk:
                continue
            if not self.rbac.can_access_metadata(user_id, chunk.metadata):
                continue
            rank += 1
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    semantic_score=round(sem, 4),
                    lexical_score=round(lex, 4),
                    hybrid_score=round(hybrid, 4),
                    rank=rank,
                )
            )
            if len(hits) >= settings.top_k:
                break

        return hits, candidates_considered, len(hits)
