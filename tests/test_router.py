from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import SourceType
from src.routing.query_router import QueryRouter


def test_routes_financial_queries():
    router = QueryRouter()
    decision = router.route("What was our Q1 revenue and EBITDA margin?")
    assert SourceType.STRUCTURED in decision.primary_sources
    assert decision.intent == "financial_reporting"


def test_routes_audit_queries():
    router = QueryRouter()
    decision = router.route("Show security audit logs for failed login attempts")
    assert SourceType.LOGS in decision.primary_sources
