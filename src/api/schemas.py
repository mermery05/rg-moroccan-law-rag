"""Pydantic request and response schemas for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

UserPerspective = Literal[
    "employee",
    "employer",
    "consumer",
    "business_owner",
    "tenant",
    "landlord",
    "borrower",
    "bank_customer",
    "data_subject",
    "citizen",
    "administrative_user",
    "other",
]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    user_perspective: UserPerspective | None = None

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        question = " ".join(value.split())
        if not 3 <= len(question) <= 1000:
            raise ValueError(
                "Question length must be between 3 and 1000 characters."
            )
        return question

    @field_validator("user_perspective", mode="before")
    @classmethod
    def _normalize_user_perspective(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            candidate = (
                value.strip().casefold().replace("-", "_").replace(" ", "_")
            )
            return candidate or None
        return value


class Citation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    article_number: str | None = None
    citation_label: str
    law_name_ar: str
    law_name_fr: str | None = None
    source_file: str | None = None
    document_id: str | None = None
    parent_node_id: str | None = None
    provision_scope: str | None = None
    parent_hierarchy: list[str] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    source_start: int | None = None
    source_end: int | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    chunk_parts: list[int] = Field(default_factory=list)
    amending_law: str | None = None
    amending_article: str | None = None
    target_law: str | None = None
    target_article: str | None = None


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    official_arabic_excerpt: str
    citations: list[Citation] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
    language: Literal["ar", "fr", "en", "darija"]
    latency_ms: int = Field(ge=0)


class LiveResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadinessChecks(BaseModel):
    configuration: Literal["ok"] = "ok"
    qdrant: Literal["ok"] = "ok"
    collection: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready"] = "ready"
    checks: ReadinessChecks
