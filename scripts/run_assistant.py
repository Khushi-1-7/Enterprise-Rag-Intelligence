#!/usr/bin/env python3
"""Interactive CLI for the enterprise RAG assistant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import QueryRequest
from src.pipeline.rag_pipeline import EnterpriseRAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Enterprise RAG Assistant CLI")
    parser.add_argument("--user-id", default="u_eng_01", help="User ID from users_roles.json")
    parser.add_argument("--query", "-q", help="Single query (omit for interactive mode)")
    parser.add_argument("--reindex", action="store_true", help="Rebuild index before querying")
    args = parser.parse_args()

    pipeline = EnterpriseRAGPipeline()
    if args.reindex or pipeline.index.chunk_count == 0:
        print("Building index…")
        n = pipeline.build_index()
        print(f"Indexed {n} chunks.\n")

    access = pipeline.explain_access(args.user_id)
    print(f"Session: {json.dumps(access, indent=2)}\n")

    def run_query(q: str) -> None:
        resp = pipeline.query(QueryRequest(query=q, user_id=args.user_id))
        print("-" * 60)
        print(f"Intent: {resp.trace.route.intent} | Confidence: {resp.confidence}")
        print(f"Grounded: {resp.grounded} | Denied: {resp.denied}")
        if resp.denial_reason:
            print(f"Denial: {resp.denial_reason}")
        print(f"\nAnswer:\n{resp.answer}\n")
        if resp.citations:
            print("Citations:")
            for i, c in enumerate(resp.citations, 1):
                print(f"  [{i}] {c.title} ({c.source_type.value}) — score {c.confidence}")
                print(f"      {c.excerpt[:120]}...")
        print(f"\nRetrieval: {resp.trace.candidates_considered} considered, "
              f"{resp.trace.candidates_after_rbac} after RBAC")
        print("-" * 60)

    if args.query:
        run_query(args.query)
        return

    print("Interactive mode. Type 'exit' to quit.\n")
    while True:
        try:
            q = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        run_query(q)


if __name__ == "__main__":
    main()
