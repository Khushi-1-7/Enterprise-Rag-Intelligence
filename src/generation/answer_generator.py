from __future__ import annotations

import re
from typing import TYPE_CHECKING

from src.config import settings
from src.models import Citation, RetrievalHit

if TYPE_CHECKING:
    pass


class AnswerGenerator:
    """Grounded answer synthesis with citations (local or OpenAI)."""

    def __init__(self) -> None:
        self.provider = settings.generation_provider.lower()

    def generate(self, query: str, hits: list[RetrievalHit]) -> tuple[str, list[Citation], float, bool]:
        if not hits:
            return (
                "I could not find authorized evidence in the enterprise knowledge base to answer this question.",
                [],
                0.0,
                False,
            )

        context_hits = hits[: settings.max_context_chunks]
        citations = self._build_citations(context_hits)
        avg_conf = sum(h.hybrid_score for h in context_hits) / len(context_hits)

        if self.provider == "openai" and settings.openai_api_key:
            answer = self._generate_openai(query, context_hits)
            grounded = True
        else:
            answer = self._generate_local(query, context_hits)
            grounded = avg_conf >= settings.min_confidence

        return answer, citations, round(avg_conf, 3), grounded

    def _build_citations(self, hits: list[RetrievalHit]) -> list[Citation]:
        citations: list[Citation] = []
        seen: set[str] = set()
        for h in hits:
            sid = h.chunk.metadata.source_id
            if sid in seen:
                continue
            seen.add(sid)
            excerpt = h.chunk.text[:240] + ("…" if len(h.chunk.text) > 240 else "")
            citations.append(
                Citation(
                    source_id=sid,
                    title=h.chunk.metadata.title,
                    source_type=h.chunk.metadata.source_type,
                    excerpt=excerpt,
                    file_path=h.chunk.metadata.file_path,
                    page=h.chunk.metadata.page,
                    confidence=h.hybrid_score,
                )
            )
        return citations

    def _generate_local(self, query: str, hits: list[RetrievalHit]) -> str:
        snippets = []
        for i, h in enumerate(hits, 1):
            snippets.append(f"[{i}] {h.chunk.text[:400]}")

        synthesis_parts: list[str] = []
        query_terms = set(re.findall(r"\w+", query.lower()))
        for h in hits[:3]:
            sentences = re.split(r"(?<=[.!?])\s+", h.chunk.text)
            best = max(
                sentences,
                key=lambda s: sum(1 for t in query_terms if t in s.lower()),
                default=h.chunk.text[:200],
            )
            synthesis_parts.append(best.strip())

        body = " ".join(synthesis_parts)
        return (
            f"Based on authorized enterprise records relevant to your question:\n\n"
            f"{body}\n\n"
            f"This response is grounded in {len(hits)} retrieved segment(s). "
            f"See citations for source attribution."
        )

    def _generate_openai(self, query: str, hits: list[RetrievalHit]) -> str:
        import httpx

        context = "\n\n".join(
            f"Source {i} ({h.chunk.metadata.title}): {h.chunk.text}"
            for i, h in enumerate(hits, 1)
        )
        system = (
            "You are an enterprise assistant. Answer ONLY using the provided context. "
            "If context is insufficient, say so. Cite sources by number. Do not invent facts."
        )
        user = f"Context:\n{context}\n\nQuestion: {query}"
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.openai_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
