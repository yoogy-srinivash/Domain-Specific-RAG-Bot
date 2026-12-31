"""Centralized application configuration powered by Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal[
    "dense",
    "bm25",
    "dense_rerank",
    "hybrid",
    "hybrid_rerank",
]

DeviceOption = Literal["auto", "cpu", "cuda"]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application & Domain
    app_name: str = "Domain-Specific Hybrid RAG Platform"
    app_version: str = "2.0.0"
    domain_name: str = "Python programming and Git version control documentation"
    log_level: str = "INFO"

    # Paths
    data_dir: Path = Path("data/raw_pdfs")
    chroma_persist_dir: Path = Path("chroma_store")
    chroma_collection_name: str = "langchain"
    bm25_index_path: Path = Path("data/bm25_index.json")
    benchmark_dir: Path = Path("data/benchmark")

    # Ingestion & Chunking
    chunk_size: int = Field(default=600, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)
    allowed_extensions: list[str] = Field(default_factory=lambda: [".pdf", ".txt", ".md"])

    # Models & Hardware
    device: DeviceOption = "auto"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_max_tokens: int = Field(default=256, ge=64, le=8192)
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_batch_size: int = Field(default=16, ge=1, le=128)
    nli_model_name: str = "cross-encoder/nli-deberta-v3-xsmall"
    enable_nli_verifier: bool = False

    # Retrieval defaults
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    dense_top_k: int = Field(default=20, ge=1, le=100)
    bm25_top_k: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=500)
    rerank_candidates: int = Field(default=15, ge=1, le=100)
    final_top_k: int = Field(default=5, ge=1, le=20)
    enable_query_rewriting: bool = False

    # Evidence gate & Refusal thresholds (heuristic defaults, tune on dev split only)
    enable_evidence_gate: bool = True
    evidence_min_score: float = Field(default=0.35, ge=0.0, le=1.0)
    evidence_min_reranker_logit: float = -3.0
    evidence_min_dense_similarity: float = Field(default=0.25, ge=0.0, le=1.0)
    refusal_message: str = (
        "I couldn't find sufficient information in the provided documents "
        "to answer this question."
    )

    # Verification
    enable_citation_verification: bool = True
    max_regeneration_attempts: int = Field(default=1, ge=0, le=2)
    nli_entailment_threshold: float = Field(default=0.55, ge=0.0, le=1.0)

    # Local LLM (Ollama)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "phi3:mini"
    ollama_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    ollama_timeout_seconds: float = Field(default=90.0, ge=5.0, le=600.0)
    ollama_max_retries: int = Field(default=2, ge=0, le=5)
    ollama_num_ctx: int = Field(default=4096, ge=512, le=32768)
    context_token_budget: int = Field(default=2000, ge=256, le=16000)

    # Database logging (SQLite by default; MySQL supported via DATABASE_URL or MYSQL_* vars)
    database_url: str | None = None
    mysql_host: str | None = None
    mysql_port: int = 3306
    mysql_user: str | None = None
    mysql_password: str | None = None
    mysql_db: str | None = None
    log_queries_to_db: bool = True
    log_qa_content: bool = True

    # API & Security
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:7860",
            "http://localhost:7860",
        ]
    )

    def resolve_device(self) -> str:
        """Resolve execution device cleanly with optional CUDA fallback."""
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def resolve_database_url(self) -> str:
        """Build SQLAlchemy database URL, preferring explicit DATABASE_URL, then MySQL, then SQLite."""
        if self.database_url:
            return self.database_url
        if self.mysql_host and self.mysql_user and self.mysql_db:
            pwd = self.mysql_password or ""
            return (
                f"mysql+pymysql://{self.mysql_user}:{pwd}"
                f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_db}"
            )
        return "sqlite:///data/rag_logs.sqlite3"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
