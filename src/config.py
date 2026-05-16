from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_root: Path = Field(default=ROOT / "data")
    index_root: Path = Field(default=ROOT / "storage" / "index")
    rbac_users: Path = Field(default=ROOT / "data" / "rbac" / "users_roles.json")
    rbac_policies: Path = Field(default=ROOT / "data" / "rbac" / "access_policies.json")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    generation_provider: str = Field(default="local", alias="GENERATION_PROVIDER")

    top_k: int = 8
    hybrid_alpha: float = 0.65
    min_confidence: float = 0.35
    chunk_size: int = 512
    chunk_overlap: int = 64
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_context_chunks: int = 6
    deny_on_empty_retrieval: bool = True
    blocked_patterns: list[str] = Field(default_factory=list)

    @classmethod
    def load(cls) -> "Settings":
        yaml_path = ROOT / "config" / "settings.yaml"
        overrides: dict[str, Any] = {}
        if yaml_path.exists():
            with yaml_path.open(encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            paths = raw.get("paths", {})
            retrieval = raw.get("retrieval", {})
            embedding = raw.get("embedding", {})
            generation = raw.get("generation", {})
            security = raw.get("security", {})
            overrides = {
                "data_root": ROOT / paths.get("data_root", "data"),
                "index_root": ROOT / paths.get("index_root", "storage/index"),
                "rbac_users": ROOT / paths.get("rbac_users", "data/rbac/users_roles.json"),
                "rbac_policies": ROOT / paths.get("rbac_policies", "data/rbac/access_policies.json"),
                "top_k": retrieval.get("top_k", 8),
                "hybrid_alpha": retrieval.get("hybrid_alpha", 0.65),
                "min_confidence": retrieval.get("min_confidence", 0.35),
                "chunk_size": retrieval.get("chunk_size", 512),
                "chunk_overlap": retrieval.get("chunk_overlap", 64),
                "embedding_model": embedding.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
                "max_context_chunks": generation.get("max_context_chunks", 6),
                "deny_on_empty_retrieval": security.get("deny_on_empty_retrieval", True),
                "blocked_patterns": security.get("blocked_patterns", []),
            }
        env_provider = os.getenv("GENERATION_PROVIDER")
        if env_provider:
            overrides["generation_provider"] = env_provider
        return cls(**overrides)


settings = Settings.load()
