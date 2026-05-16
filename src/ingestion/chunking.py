from __future__ import annotations

import hashlib
import re
from typing import Iterable

from src.config import settings


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    size = chunk_size or settings.chunk_size
    ov = overlap or settings.chunk_overlap
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(0, end - ov)
    return chunks


def stable_chunk_id(source_id: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source_id}:{index}:{text[:80]}".encode()).hexdigest()[:16]
    return f"{source_id}_c{index}_{digest}"
