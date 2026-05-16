#!/usr/bin/env python3
"""Build the enterprise vector index from synthetic data."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.rag_pipeline import EnterpriseRAGPipeline


def main() -> None:
    pipeline = EnterpriseRAGPipeline()
    count = pipeline.build_index()
    print(f"Indexed {count} chunks into {pipeline.index.index_root}")


if __name__ == "__main__":
    main()
