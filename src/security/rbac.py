from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import settings
from src.models import ChunkMetadata, DocumentChunk, SourceType


class RBACEnforcer:
    """Role-based access control over indexed enterprise resources."""

    def __init__(
        self,
        users_path: Path | None = None,
        policies_path: Path | None = None,
    ) -> None:
        self.users_path = users_path or settings.rbac_users
        self.policies_path = policies_path or settings.rbac_policies
        self._users: dict[str, dict[str, Any]] = {}
        self._policies: dict[str, Any] = {}
        self._reload()

    def _reload(self) -> None:
        with self.users_path.open(encoding="utf-8") as f:
            users_data = json.load(f)
        with self.policies_path.open(encoding="utf-8") as f:
            self._policies = json.load(f)
        self._users = {u["user_id"]: u for u in users_data.get("users", [])}
        self._clearance_order = self._policies.get("clearance_hierarchy", [])

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        return self._users.get(user_id)

    def get_role_policy(self, role: str) -> dict[str, Any] | None:
        return self._policies.get("roles", {}).get(role)

    def _clearance_index(self, level: str) -> int:
        try:
            return self._clearance_order.index(level)
        except ValueError:
            return -1

    def can_access_metadata(self, user_id: str, meta: ChunkMetadata) -> bool:
        user = self.get_user(user_id)
        if not user:
            return False
        policy = self.get_role_policy(user["role"])
        if not policy:
            return False

        user_clearance = policy.get("clearance", "public")
        if self._clearance_index(meta.clearance) > self._clearance_index(user_clearance):
            return False

        allowed_depts = policy.get("departments", [])
        if "*" not in allowed_depts and meta.department not in allowed_depts:
            if meta.department != "public":
                return False

        allowed_sources = policy.get("sources", [])
        if meta.source_type.value not in allowed_sources:
            return False

        return True

    def filter_chunks(self, user_id: str, chunks: list[DocumentChunk]) -> list[DocumentChunk]:
        return [c for c in chunks if self.can_access_metadata(user_id, c.metadata)]

    def describe_access(self, user_id: str) -> dict[str, Any]:
        user = self.get_user(user_id)
        if not user:
            return {"allowed": False, "reason": "Unknown user"}
        policy = self.get_role_policy(user["role"])
        if not policy:
            return {"allowed": False, "reason": "Unknown role"}
        return {
            "allowed": True,
            "user_id": user_id,
            "role": user["role"],
            "department": user.get("department"),
            "clearance": policy.get("clearance"),
            "sources": policy.get("sources"),
            "departments": policy.get("departments"),
        }

    def is_sensitive_query_blocked(self, query: str) -> str | None:
        lowered = query.lower()
        for pattern in settings.blocked_patterns:
            if pattern.lower() in lowered:
                return f"Query blocked by security policy (matched: {pattern!r})"
        return None
