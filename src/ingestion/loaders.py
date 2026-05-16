from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator

from pypdf import PdfReader

from src.ingestion.chunking import chunk_text, stable_chunk_id
from src.models import ChunkMetadata, DocumentChunk, SourceType


def _meta(
    source_id: str,
    source_type: SourceType,
    title: str,
    department: str,
    clearance: str,
    file_path: str | None = None,
    **extra,
) -> ChunkMetadata:
    return ChunkMetadata(
        source_id=source_id,
        source_type=source_type,
        title=title,
        department=department,
        clearance=clearance,
        file_path=file_path,
        extra=extra,
    )


def load_pdf_documents(pdf_dir: Path) -> Iterator[DocumentChunk]:
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        meta_path = pdf_path.with_suffix(".meta.json")
        meta_defaults = {
            "department": "public",
            "clearance": "internal",
            "title": pdf_path.stem.replace("_", " ").title(),
        }
        if meta_path.exists():
            with meta_path.open(encoding="utf-8") as f:
                meta_defaults.update(json.load(f))

        full_text_parts: list[str] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                full_text_parts.append(text)

        combined = "\n".join(full_text_parts)
        source_id = f"pdf:{pdf_path.stem}"
        for idx, piece in enumerate(chunk_text(combined)):
            yield DocumentChunk(
                chunk_id=stable_chunk_id(source_id, idx, piece),
                text=piece,
                metadata=_meta(
                    source_id=source_id,
                    source_type=SourceType.DOCUMENTS,
                    title=meta_defaults["title"],
                    department=meta_defaults["department"],
                    clearance=meta_defaults["clearance"],
                    file_path=str(pdf_path),
                    doc_type="pdf",
                ),
            )


def load_csv_structured(csv_dir: Path) -> Iterator[DocumentChunk]:
    for csv_path in sorted(csv_dir.glob("*.csv")):
        meta_path = csv_path.with_suffix(".meta.json")
        meta_defaults = {
            "department": "operations",
            "clearance": "internal",
            "title": csv_path.stem.replace("_", " ").title(),
        }
        if meta_path.exists():
            with meta_path.open(encoding="utf-8") as f:
                meta_defaults.update(json.load(f))

        with csv_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row_idx, row in enumerate(reader):
                row_text = "; ".join(f"{k}: {v}" for k, v in row.items() if v)
                source_id = f"csv:{csv_path.stem}:row{row_idx}"
                yield DocumentChunk(
                    chunk_id=stable_chunk_id(source_id, 0, row_text),
                    text=row_text,
                    metadata=_meta(
                        source_id=source_id,
                        source_type=SourceType.STRUCTURED,
                        title=meta_defaults["title"],
                        department=meta_defaults["department"],
                        clearance=meta_defaults["clearance"],
                        file_path=str(csv_path),
                        row_id=str(row_idx),
                        table=csv_path.stem,
                    ),
                )


def load_json_logs(log_dir: Path) -> Iterator[DocumentChunk]:
    for json_path in sorted(log_dir.glob("*.json")):
        if json_path.name.endswith(".meta.json"):
            continue
        with json_path.open(encoding="utf-8") as f:
            payload = json.load(f)

        meta_defaults = {
            "department": "operations",
            "clearance": "internal",
            "title": json_path.stem.replace("_", " ").title(),
        }
        meta_path = json_path.with_suffix(".meta.json")
        if meta_path.exists():
            with meta_path.open(encoding="utf-8") as f:
                meta_defaults.update(json.load(f))

        entries = payload if isinstance(payload, list) else payload.get("events", [payload])
        for idx, entry in enumerate(entries):
            if isinstance(entry, dict):
                text = json.dumps(entry, ensure_ascii=False)
                event_id = entry.get("event_id", f"evt_{idx}")
            else:
                text = str(entry)
                event_id = f"evt_{idx}"
            source_id = f"log:{json_path.stem}:{event_id}"
            yield DocumentChunk(
                chunk_id=stable_chunk_id(source_id, 0, text),
                text=text,
                metadata=_meta(
                    source_id=source_id,
                    source_type=SourceType.LOGS,
                    title=meta_defaults["title"],
                    department=meta_defaults["department"],
                    clearance=meta_defaults["clearance"],
                    file_path=str(json_path),
                    event_id=event_id,
                ),
            )


def load_compliance_records(compliance_dir: Path) -> Iterator[DocumentChunk]:
    for json_path in sorted(compliance_dir.glob("*.json")):
        with json_path.open(encoding="utf-8") as f:
            records = json.load(f)
        meta_path = json_path.with_suffix(".meta.json")
        meta_defaults = {
            "department": "compliance",
            "clearance": "restricted",
            "title": json_path.stem.replace("_", " ").title(),
        }
        if meta_path.exists():
            with meta_path.open(encoding="utf-8") as f:
                meta_defaults.update(json.load(f))

        for rec in records if isinstance(records, list) else [records]:
            text = (
                f"Regulation: {rec.get('regulation')}; Control: {rec.get('control_id')}; "
                f"Status: {rec.get('status')}; Summary: {rec.get('summary')}; "
                f"Owner: {rec.get('owner')}; Last review: {rec.get('last_review')}"
            )
            rid = rec.get("record_id", "unknown")
            source_id = f"compliance:{json_path.stem}:{rid}"
            for cidx, piece in enumerate(chunk_text(text)):
                yield DocumentChunk(
                    chunk_id=stable_chunk_id(source_id, cidx, piece),
                    text=piece,
                    metadata=_meta(
                        source_id=source_id,
                        source_type=SourceType.COMPLIANCE,
                        title=meta_defaults["title"],
                        department=meta_defaults["department"],
                        clearance=meta_defaults.get("clearance", "restricted"),
                        file_path=str(json_path),
                        record_id=rid,
                    ),
                )


def ingest_all(data_root: Path) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    loaders = [
        (data_root / "documents" / "pdfs", load_pdf_documents),
        (data_root / "structured", load_csv_structured),
        (data_root / "logs", load_json_logs),
        (data_root / "compliance", load_compliance_records),
    ]
    for directory, loader in loaders:
        if directory.exists():
            chunks.extend(list(loader(directory)))
    return chunks
