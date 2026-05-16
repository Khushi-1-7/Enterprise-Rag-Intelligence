from __future__ import annotations

import json
import pickle
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config import settings
from src.models import DocumentChunk, SourceType


class IndexStore:
    """Persistent vector index with metadata for RBAC filtering."""

    COLLECTION = "enterprise_chunks"

    def __init__(self, index_root: Path | None = None) -> None:
        self.index_root = index_root or settings.index_root
        self.index_root.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.index_root / "chroma"),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25_path = self.index_root / "bm25_corpus.pkl"
        self._chunk_map_path = self.index_root / "chunk_map.json"
        self._chunks_by_id: dict[str, DocumentChunk] = {}
        self._load_chunk_map()

    def _load_chunk_map(self) -> None:
        if self._chunk_map_path.exists():
            raw = json.loads(self._chunk_map_path.read_text(encoding="utf-8"))
            for cid, payload in raw.items():
                self._chunks_by_id[cid] = DocumentChunk.model_validate(payload)

    def _save_chunk_map(self) -> None:
        payload = {cid: ch.model_dump() for cid, ch in self._chunks_by_id.items()}
        self._chunk_map_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @property
    def chunk_count(self) -> int:
        return len(self._chunks_by_id)

    def clear(self) -> None:
        self._client.delete_collection(self.COLLECTION)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._chunks_by_id.clear()
        if self._bm25_path.exists():
            self._bm25_path.unlink()
        if self._chunk_map_path.exists():
            self._chunk_map_path.unlink()

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "source_id": c.metadata.source_id,
                "source_type": c.metadata.source_type.value,
                "department": c.metadata.department,
                "clearance": c.metadata.clearance,
                "title": c.metadata.title,
            }
            for c in chunks
        ]
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        for ch in chunks:
            self._chunks_by_id[ch.chunk_id] = ch
        self._save_chunk_map()
        self._persist_bm25_corpus()

    def _persist_bm25_corpus(self) -> None:
        corpus = [self._chunks_by_id[cid].text for cid in self._chunks_by_id]
        with self._bm25_path.open("wb") as f:
            pickle.dump(corpus, f)

    def get_corpus_and_ids(self) -> tuple[list[str], list[str]]:
        ids = list(self._chunks_by_id.keys())
        corpus = [self._chunks_by_id[i].text for i in ids]
        return corpus, ids

    def get_chunk(self, chunk_id: str) -> DocumentChunk | None:
        return self._chunks_by_id.get(chunk_id)

    def semantic_search(
        self,
        query_embedding: list[float],
        top_k: int,
        source_filter: list[SourceType] | None = None,
    ) -> list[tuple[str, float]]:
        where = None
        if source_filter:
            types = [s.value for s in source_filter]
            where = {"source_type": {"$in": types}} if len(types) > 1 else {"source_type": types[0]}

        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, max(1, self.chunk_count)),
            where=where,
            include=["distances"],
        )
        ids = result["ids"][0] if result["ids"] else []
        distances = result["distances"][0] if result["distances"] else []
        scored: list[tuple[str, float]] = []
        for cid, dist in zip(ids, distances):
            semantic = 1.0 - float(dist)
            scored.append((cid, semantic))
        return scored
