from __future__ import annotations

import re

from src.models import RouteDecision, SourceType

INTENT_PATTERNS: list[tuple[str, list[SourceType], list[str]]] = [
    (
        "audit_and_security",
        [SourceType.LOGS, SourceType.COMPLIANCE],
        [r"\baudit\b", r"\blog\b", r"\balert\b", r"\bsecurity incident\b", r"\baccess\b"],
    ),
    (
        "financial_reporting",
        [SourceType.STRUCTURED, SourceType.DOCUMENTS],
        [r"\brevenue\b", r"\bbudget\b", r"\bexpense\b", r"\bfinancial\b", r"\bquarter\b"],
    ),
    (
        "hr_policy",
        [SourceType.DOCUMENTS, SourceType.STRUCTURED],
        [r"\bemployee\b", r"\bhr\b", r"\bleave\b", r"\bbenefit\b", r"\bpayroll\b"],
    ),
    (
        "engineering_ops",
        [SourceType.LOGS, SourceType.STRUCTURED, SourceType.DOCUMENTS],
        [r"\bapi\b", r"\boutage\b", r"\bdeploy\b", r"\binfrastructure\b", r"\bsla\b"],
    ),
    (
        "compliance_regulatory",
        [SourceType.COMPLIANCE, SourceType.DOCUMENTS],
        [r"\bgdpr\b", r"\bsox\b", r"\bcompliance\b", r"\bregulation\b", r"\bretention\b"],
    ),
]


class QueryRouter:
    """Query-aware routing to relevant enterprise data silos."""

    def route(self, query: str) -> RouteDecision:
        lowered = query.lower()
        scores: dict[SourceType, float] = {s: 0.0 for s in SourceType}
        matched_intent = "general_enterprise"
        intent_confidence = 0.4
        keywords: list[str] = []

        for intent, sources, patterns in INTENT_PATTERNS:
            hits = 0
            for pat in patterns:
                if re.search(pat, lowered):
                    hits += 1
                    keywords.append(pat.strip("\\b"))
            if hits:
                matched_intent = intent
                intent_confidence = min(0.95, 0.5 + 0.15 * hits)
                for src in sources:
                    scores[src] += hits

        if max(scores.values()) == 0:
            primary = list(SourceType)
        else:
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            primary = [s for s, v in ranked if v > 0]
            if not primary:
                primary = list(SourceType)

        return RouteDecision(
            primary_sources=primary,
            intent=matched_intent,
            keywords=keywords[:8],
            confidence=round(intent_confidence, 3),
        )
