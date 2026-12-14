"""Configuration for Group 125 Self-Corrective Agentic RAG workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional


def _load_dotenv_if_present(env_path: Path = Path(".env")) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def validate_max_retries(max_retries: int) -> int:
    """Validate that max_retries is within the assignment bounds [1, 3]."""
    if not isinstance(max_retries, int) or max_retries < 1 or max_retries > 3:
        raise ValueError("max_retries must be an integer between 1 and 3 (inclusive)")
    return max_retries


@dataclass
class RAGConfig:
    """Runtime configuration for retrieval, grading, rewriting, generation, and verification."""

    index_path: Path = field(default_factory=lambda: Path("indexes/finance-approved.zip"))
    top_k: int = 5
    max_retries: int = 2

    # Relevance grading & sufficiency thresholds.
    # Cosine similarity is a ranking signal, not standalone proof of relevance.
    min_cosine_score: float = 0.25
    strong_cosine_score: float = 0.55
    min_relevant_passages: int = 1

    # LLM configuration (loaded from environment; never hardcode API keys).
    llm_provider: str = "auto"  # auto | openai | gemini | openai_compatible | local
    llm_model: str = ""
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        self.index_path = Path(self.index_path)
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        validate_max_retries(self.max_retries)
        if not 0.0 <= self.min_cosine_score <= 1.0:
            raise ValueError("min_cosine_score must be between 0.0 and 1.0")
        if not 0.0 <= self.strong_cosine_score <= 1.0:
            raise ValueError("strong_cosine_score must be between 0.0 and 1.0")
        if self.min_relevant_passages < 1:
            raise ValueError("min_relevant_passages must be >= 1")

    @classmethod
    def from_env(cls, env_path: Path = Path(".env")) -> "RAGConfig":
        """Build configuration from environment variables and optional .env file."""
        _load_dotenv_if_present(env_path)

        provider = os.environ.get("RAG_LLM_PROVIDER", "auto").strip().lower()
        api_key = (
            os.environ.get("RAG_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or None
        )
        api_base = (
            os.environ.get("RAG_API_BASE")
            or os.environ.get("OPENAI_BASE_URL")
            or None
        )
        model = os.environ.get("RAG_MODEL", "").strip()

        if provider == "auto":
            if os.environ.get("RAG_API_BASE") or os.environ.get("OPENAI_BASE_URL"):
                provider = "openai_compatible"
            elif os.environ.get("OPENAI_API_KEY"):
                provider = "openai"
            elif os.environ.get("GEMINI_API_KEY"):
                provider = "gemini"
            else:
                provider = "local"

        if not model:
            if provider in ("openai", "openai_compatible"):
                model = "gpt-4o-mini"
            elif provider == "gemini":
                model = "gemini-2.5-flash"
            else:
                model = "local-heuristic-v1"

        return cls(
            index_path=Path(os.environ.get("RAG_INDEX_PATH", "indexes/finance-approved.zip")),
            top_k=int(os.environ.get("RAG_TOP_K", "5")),
            max_retries=int(os.environ.get("RAG_MAX_RETRIES", "2")),
            min_cosine_score=float(os.environ.get("RAG_MIN_COSINE_SCORE", "0.25")),
            strong_cosine_score=float(os.environ.get("RAG_STRONG_COSINE_SCORE", "0.55")),
            min_relevant_passages=int(os.environ.get("RAG_MIN_RELEVANT_PASSAGES", "1")),
            llm_provider=provider,
            llm_model=model,
            api_key=api_key,
            api_base=api_base,
            timeout_seconds=float(os.environ.get("RAG_TIMEOUT_SECONDS", "30.0")),
        )
