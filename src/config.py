"""Typed application settings loaded from the project .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def secret_value(value: SecretStr | None) -> str | None:
    """Return a usable secret string, treating blank values as unset."""
    if value is None:
        return None
    raw = value.get_secret_value().strip().strip('"').strip("'")
    return raw or None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8-sig",
        case_sensitive=False,
        extra="ignore",
    )

    # Azure Blob Storage
    azure_storage_connection_string: SecretStr
    azure_storage_container_name: str = Field(min_length=1)

    # Azure AI Document Intelligence
    azure_di_endpoint: str = Field(min_length=1)
    azure_di_key: SecretStr
    azure_di_locale: str | None = None
    # The F0 tier accepts at most 2 pages per prebuilt-layout request.
    azure_di_max_pages_per_request: int = Field(default=2, ge=1, le=1000)
    # F0 is limited to 20 requests/minute; keep a delay between page-batch calls.
    azure_di_request_interval_seconds: float = Field(default=3.0, ge=0.0)

    # Qdrant Cloud (optional so that dry-run ingestion works without it)
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = Field(
        default="moroccan_law_qalam_e5_small_v1", min_length=1
    )

    # Hugging Face dense embeddings (local FastEmbed ONNX, no paid inference)
    hf_embedding_model: str = "intfloat/multilingual-e5-small"
    hf_embedding_dim: int = Field(default=384, gt=0)
    hf_embedding_batch_size: int = Field(default=16, ge=1, le=128)

    # Groq generation
    groq_api_key: SecretStr | None = None
    groq_model: str = "qwen/qwen3.8-27b"
    groq_reasoning_effort: Literal["low", "medium", "high"] | None = "low"
    groq_timeout_seconds: float = Field(default=60.0, gt=0)
    # Explicit retry policy: 1 retries once after a rate-limit error.
    groq_max_retries: int = Field(default=1, ge=0, le=5)

    # HTTP API
    api_access_key: SecretStr | None = None
    api_cors_origins: str = ""
    api_request_timeout_seconds: float = Field(default=300.0, gt=0)
    api_readiness_timeout_seconds: float = Field(default=5.0, gt=0)

    # Langfuse tracing (optional)
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Retrieval
    retrieval_prefetch_limit: int = Field(default=24, ge=1)
    retrieval_top_k: int = Field(default=10, ge=1)
    rerank_top_k: int = Field(default=5, ge=1)
    flashrank_model: str = "miniReranker_arabic_v1"
    # 5 = the reranked seeds only; keeps grader/generator prompts within the
    # on-demand Groq 7000 ITPM tier while preserving every seed.
    rag_context_max_chunks: int = Field(default=5, ge=1, le=80)
    rag_context_fetch_limit: int = Field(default=64, ge=1, le=512)
    rag_enable_multi_query: bool = False
    rag_enable_terminology_mapping: bool = False
    rag_enable_concept_registry: bool = False
    # Graph-lite: approved-only one-hop explicit-reference concept traversal.
    rag_enable_concept_graph: bool = False
    # In-process cache for grounded answers (normalized question + perspective).
    rag_answer_cache_ttl_seconds: int = Field(default=600, ge=0)
    rag_answer_cache_max_entries: int = Field(default=128, ge=1)

    # Ingestion
    data_dir: Path = Path("data")
    chunk_max_chars: int = Field(default=1600, ge=300)
    chunk_min_chars: int = Field(default=30, ge=1)
    index_batch_size: int = Field(default=64, ge=1, le=512)

    @field_validator(
        "qdrant_url",
        "qdrant_api_key",
        "groq_api_key",
        "groq_reasoning_effort",
        "api_access_key",
        "langfuse_public_key",
        "langfuse_secret_key",
        "azure_di_locale",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("azure_di_endpoint")
    @classmethod
    def _normalize_endpoint(cls, value: str) -> str:
        endpoint = value.strip().strip('"').strip("'").rstrip("/")
        if not endpoint.startswith(("https://", "http://")):
            raise ValueError("AZURE_DI_ENDPOINT must be an http(s) URL")
        return endpoint

    @field_validator("azure_storage_container_name", "qdrant_url", "qdrant_collection")
    @classmethod
    def _strip_optional_quotes(cls, value: str | None) -> str | None:
        return value.strip().strip('"').strip("'") if value else value

    @field_validator("data_dir")
    @classmethod
    def _resolve_data_dir(cls, value: Path) -> Path:
        path = value.expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path

    @field_validator("api_cors_origins")
    @classmethod
    def _validate_cors_origins(cls, value: str) -> str:
        origins = [item.strip().rstrip("/") for item in value.split(",") if item.strip()]
        if "*" in origins:
            raise ValueError(
                "API_CORS_ORIGINS must be an explicit allowlist; '*' is not allowed."
            )
        return ",".join(origins)

    @property
    def cors_origins(self) -> tuple[str, ...]:
        return tuple(
            item.strip()
            for item in self.api_cors_origins.split(",")
            if item.strip()
        )

    @model_validator(mode="after")
    def _validate_retrieval_limits(self) -> "Settings":
        if self.retrieval_top_k > self.retrieval_prefetch_limit:
            raise ValueError("RETRIEVAL_TOP_K cannot exceed RETRIEVAL_PREFETCH_LIMIT")
        if self.rerank_top_k > self.retrieval_top_k:
            raise ValueError("RERANK_TOP_K cannot exceed RETRIEVAL_TOP_K")
        return self

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def extracted_dir(self) -> Path:
        return self.data_dir / "extracted"

    @property
    def chunks_dir(self) -> Path:
        return self.data_dir / "chunks"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / ".cache"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
