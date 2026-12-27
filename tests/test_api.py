"""Phase 5 API tests using injected graph and Qdrant dependencies."""

from __future__ import annotations

import asyncio
import copy
import threading
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from groq import APITimeoutError, RateLimitError
from pydantic import SecretStr
from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from src.api.main import create_app

ANSWER_KEYS = {
    "answer",
    "official_arabic_excerpt",
    "citations",
    "confidence_score",
    "language",
    "latency_ms",
}


def _settings(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "api_access_key": None,
        "api_cors_origins": "",
        "api_request_timeout_seconds": 10.0,
        "api_readiness_timeout_seconds": 2.0,
        "qdrant_url": "http://localhost:6333",
        "qdrant_collection": "test_collection",
        "hf_embedding_dim": 384,
        "hf_embedding_model": "intfloat/multilingual-e5-small",
        "groq_api_key": SecretStr("test-groq-key"),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _citation() -> dict[str, Any]:
    return {
        "article_number": "363",
        "citation_label": "المادة 363",
        "law_name_ar": "مدونة الشغل",
        "law_name_fr": "Code du Travail",
        "source_file": "code_travail.pdf",
        "document_id": "doc-hash",
        "parent_node_id": "node-363",
        "provision_scope": "main",
        "parent_hierarchy": ["الباب الأول"],
        "page_start": 64,
        "page_end": 64,
        "source_start": 100,
        "source_end": 200,
        "chunk_ids": ["chunk-1"],
        "chunk_parts": [1],
        "amending_law": None,
        "amending_article": None,
        "target_law": None,
        "target_article": None,
    }


def _result(language: str = "ar") -> dict[str, Any]:
    answer = {
        "ar": "يجب على المشغل أداء الأجر في الأجل القانوني.",
        "fr": "L'employeur doit payer le salaire dans le délai légal.",
        "en": "The employer must pay wages within the statutory deadline.",
        "darija": "المشغل خاصو يؤدي الأجرة فالمدة القانونية.",
    }[language]
    return {
        "answer": answer,
        "official_arabic_excerpt": "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام.",
        "citations": [_citation()],
        "confidence_score": 0.75,
        "language": language,
        "latency_ms": 1234,
    }


class _MockRAG:
    def __init__(
        self,
        *,
        result: dict[str, Any] | None = None,
        error: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self.result = result if result is not None else _result()
        self.error = error
        self.delay_seconds = delay_seconds
        self.calls: list[str] = []

    def answer(self, question: str) -> dict[str, Any]:
        self.calls.append(question)
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        return copy.deepcopy(self.result)


class _BlockingRAG:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def answer(self, question: str) -> dict[str, Any]:
        self.calls += 1
        self.started.set()
        self.release.wait(timeout=10)
        return _result("ar")


class _FakeQdrant:
    def __init__(
        self,
        info: Any | None = None,
        error: Exception | None = None,
    ) -> None:
        self.info = info
        self.error = error
        self.collection_name: str | None = None
        self.closed = False

    def get_collection(self, name: str) -> Any:
        self.collection_name = name
        if self.error is not None:
            raise self.error
        return self.info

    def close(self) -> None:
        self.closed = True


def _collection_info(
    *,
    size: int = 384,
    distance: Any = models.Distance.COSINE,
    modifier: Any = models.Modifier.IDF,
    include_dense: bool = True,
    include_sparse: bool = True,
) -> SimpleNamespace:
    vectors: dict[str, Any] = {}
    if include_dense:
        vectors["dense"] = SimpleNamespace(size=size, distance=distance)
    sparse: dict[str, Any] = {}
    if include_sparse:
        sparse["sparse"] = SimpleNamespace(modifier=modifier)
    return SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(vectors=vectors, sparse_vectors=sparse)
        )
    )


def _app(
    rag: Any,
    *,
    settings: Any | None = None,
    qdrant_client_factory: Any | None = None,
) -> Any:
    return create_app(
        settings=settings or _settings(),
        rag_service=rag,
        qdrant_client_factory=qdrant_client_factory,
    )


def test_arabic_question_returns_success_and_exact_contract() -> None:
    rag = _MockRAG(result=_result("ar"))
    with TestClient(_app(rag)) as client:
        response = client.post(
            "/v1/ask",
            json={"question": "ما هي المدة التي يجب فيها أداء الأجر؟"},
        )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == ANSWER_KEYS
    assert response.headers["x-process-time-ms"].isdigit()
    assert body["answer"] == _result("ar")["answer"]
    assert body["official_arabic_excerpt"]
    assert body["confidence_score"] == 0.75
    assert body["language"] == "ar"
    assert body["latency_ms"] == 1234
    assert body["citations"][0]["article_number"] == "363"
    assert body["citations"][0]["citation_label"] == "المادة 363"
    assert "node_timings_ms" not in body
    assert rag.calls == ["ما هي المدة التي يجب فيها أداء الأجر؟"]


def test_optional_user_perspective_is_forwarded_only_when_supplied() -> None:
    class _PerspectiveRAG:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None]] = []

        def answer(
            self, question: str, *, user_perspective: str | None = None
        ) -> dict[str, Any]:
            self.calls.append((question, user_perspective))
            return _result("fr")

    rag = _PerspectiveRAG()
    with TestClient(_app(rag)) as client:
        plain = client.post(
            "/v1/ask", json={"question": "Quel est le délai de paiement ?"}
        )
        with_perspective = client.post(
            "/v1/ask",
            json={
                "question": "Quel est le délai de paiement ?",
                "user_perspective": "Employee",
            },
        )
        invalid = client.post(
            "/v1/ask",
            json={
                "question": "Quel est le délai de paiement ?",
                "user_perspective": "astronaut",
            },
        )

    assert plain.status_code == 200
    assert with_perspective.status_code == 200
    assert invalid.status_code == 422
    assert rag.calls == [
        ("Quel est le délai de paiement ?", None),
        ("Quel est le délai de paiement ?", "employee"),
    ]


@pytest.mark.parametrize(
    ("language", "question"),
    [
        ("fr", "Quel est le délai de paiement du salaire ?"),
        ("en", "What is the deadline for paying wages?"),
        ("darija", "شنو هي المدة ديال أداء الأجرة عند المشغل؟"),
    ],
)
def test_french_english_and_darija_questions(language: str, question: str) -> None:
    rag = _MockRAG(result=_result(language))
    with TestClient(_app(rag)) as client:
        response = client.post("/v1/ask", json={"question": question})

    assert response.status_code == 200
    assert response.json()["language"] == language
    assert rag.calls == [question]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "ab"},
        {"question": "x" * 1001},
        {"question": None},
        {"question": "What is the rule?", "unexpected": True},
    ],
)
def test_invalid_questions_are_rejected_without_calling_the_graph(
    payload: dict[str, Any],
) -> None:
    rag = _MockRAG()
    with TestClient(_app(rag)) as client:
        response = client.post("/v1/ask", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert rag.calls == []


def test_missing_and_invalid_bearer_token_when_auth_is_enabled() -> None:
    rag = _MockRAG()
    settings = _settings(api_access_key=SecretStr("top-secret"))
    with TestClient(_app(rag, settings=settings)) as client:
        missing = client.post("/v1/ask", json={"question": "What is the rule?"})
        wrong = client.post(
            "/v1/ask",
            json={"question": "What is the rule?"},
            headers={"Authorization": "Bearer wrong-key"},
        )
        success = client.post(
            "/v1/ask",
            json={"question": "What is the rule?"},
            headers={"Authorization": "Bearer top-secret"},
        )

    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "authentication_required"
    assert missing.headers["www-authenticate"] == "Bearer"
    assert wrong.status_code == 401
    assert wrong.json()["error"]["code"] == "invalid_token"
    assert success.status_code == 200
    assert rag.calls == ["What is the rule?"]


def test_auth_is_not_required_when_no_access_key_is_configured() -> None:
    rag = _MockRAG()
    with TestClient(_app(rag)) as client:
        response = client.post("/v1/ask", json={"question": "What is the rule?"})

    assert response.status_code == 200
    assert rag.calls == ["What is the rule?"]


@pytest.mark.parametrize(
    ("error", "status_code", "code"),
    [
        (
            APITimeoutError(
                request=httpx.Request(
                    "POST", "https://api.groq.com/openai/v1/chat/completions"
                )
            ),
            504,
            "groq_timeout",
        ),
        (
            RateLimitError(
                "rate limited",
                response=httpx.Response(
                    429,
                    request=httpx.Request(
                        "POST", "https://api.groq.com/openai/v1/chat/completions"
                    ),
                ),
                body=None,
            ),
            429,
            "groq_rate_limit",
        ),
    ],
)
def test_groq_timeout_and_rate_limit_errors(
    error: Exception,
    status_code: int,
    code: str,
) -> None:
    rag = _MockRAG(error=error)
    with TestClient(_app(rag)) as client:
        response = client.post("/v1/ask", json={"question": "What is the rule?"})

    assert response.status_code == status_code
    body = response.json()
    assert body["error"]["code"] == code
    assert "Traceback" not in response.text
    assert "groq" not in body["error"]["message"].casefold().replace(
        "language model", ""
    ).replace("rate limit", "")
    assert rag.calls == ["What is the rule?"]


def test_qdrant_unavailable_returns_503_without_internal_details() -> None:
    error = ResponseHandlingException(ConnectionError("connection refused"))
    rag = _MockRAG(error=error)
    with TestClient(_app(rag)) as client:
        response = client.post("/v1/ask", json={"question": "What is the rule?"})

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "qdrant_unavailable"
    assert "connection refused" not in response.text
    assert "Traceback" not in response.text


def test_missing_configuration_returns_503() -> None:
    settings = _settings(groq_api_key=None)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        response = client.post("/v1/ask", json={"question": "What is the rule?"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "configuration_error"
    assert "GROQ_API_KEY" not in response.text


def test_malformed_graph_result_returns_502() -> None:
    rag = _MockRAG(result={"answer": "only one field"})
    with TestClient(_app(rag)) as client:
        response = client.post("/v1/ask", json={"question": "What is the rule?"})

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "malformed_graph_result"
    assert rag.calls == ["What is the rule?"]


def test_unexpected_error_returns_500_without_internal_details() -> None:
    rag = _MockRAG(error=RuntimeError("secret internal detail"))
    with TestClient(_app(rag)) as client:
        response = client.post("/v1/ask", json={"question": "What is the rule?"})

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret internal detail" not in response.text
    assert "Traceback" not in response.text


def test_health_and_readiness_endpoints() -> None:
    fake = _FakeQdrant(_collection_info())
    rag = _MockRAG()
    with TestClient(
        _app(rag, qdrant_client_factory=lambda settings: fake)
    ) as client:
        live = client.get("/health/live")
        ready = client.get("/health/ready")

    assert live.status_code == 200
    assert live.json() == {"status": "ok"}
    assert ready.status_code == 200
    assert ready.json() == {
        "status": "ready",
        "checks": {
            "configuration": "ok",
            "qdrant": "ok",
            "collection": "ok",
        },
    }
    assert fake.collection_name == "test_collection"
    assert fake.closed is True
    assert rag.calls == []


def test_live_health_does_not_touch_qdrant() -> None:
    def explode(settings: Any) -> Any:
        raise AssertionError("live health must not create a Qdrant client")

    rag = _MockRAG()
    with TestClient(_app(rag, qdrant_client_factory=explode)) as client:
        response = client.get("/health/live")

    assert response.status_code == 200


def test_readiness_reports_unavailable_and_misconfigured_qdrant() -> None:
    failing = _FakeQdrant(
        error=ResponseHandlingException(ConnectionError("down"))
    )
    with TestClient(
        _app(_MockRAG(), qdrant_client_factory=lambda settings: failing)
    ) as client:
        unavailable = client.get("/health/ready")
    assert unavailable.status_code == 503
    assert unavailable.json()["checks"]["qdrant"] == "unavailable"
    assert unavailable.json()["error"]["code"] == "qdrant_unavailable"

    missing = _FakeQdrant(
        error=UnexpectedResponse(
            status_code=404,
            reason_phrase="Not Found",
            content=b"",
            headers=httpx.Headers(),
        )
    )
    with TestClient(
        _app(_MockRAG(), qdrant_client_factory=lambda settings: missing)
    ) as client:
        absent = client.get("/health/ready")
    assert absent.status_code == 503
    assert absent.json()["checks"]["collection"] == "missing"
    assert absent.json()["error"]["code"] == "collection_missing"

    misconfigured = _FakeQdrant(_collection_info(size=768))
    with TestClient(
        _app(
            _MockRAG(),
            qdrant_client_factory=lambda settings: misconfigured,
        )
    ) as client:
        wrong_size = client.get("/health/ready")
    assert wrong_size.status_code == 503
    assert wrong_size.json()["checks"]["collection"] == "misconfigured"
    assert wrong_size.json()["error"]["code"] == "collection_misconfigured"


def test_readiness_requires_qdrant_configuration() -> None:
    rag = _MockRAG()
    app = create_app(settings=_settings(qdrant_url=None), rag_service=rag)
    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["checks"]["configuration"] == "failed"
    assert response.json()["error"]["code"] == "configuration_error"


def test_readiness_requires_model_configuration() -> None:
    rag = _MockRAG()
    app = create_app(settings=_settings(groq_api_key=None), rag_service=rag)
    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["checks"]["configuration"] == "failed"
    assert response.json()["error"]["code"] == "configuration_error"


def test_graph_is_invoked_exactly_once_per_request() -> None:
    rag = _MockRAG()
    with TestClient(_app(rag)) as client:
        response = client.post(
            "/v1/ask", json={"question": "هل يجوز أداء الأجر خلال الراحة؟"}
        )

    assert response.status_code == 200
    assert len(rag.calls) == 1


def test_request_timeout_returns_504() -> None:
    rag = _MockRAG(delay_seconds=0.3)
    settings = _settings(api_request_timeout_seconds=0.05)
    with TestClient(_app(rag, settings=settings)) as client:
        response = client.post("/v1/ask", json={"question": "What is the rule?"})

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "request_timeout"
    assert rag.calls == ["What is the rule?"]


def test_long_running_request_does_not_block_the_event_loop() -> None:
    rag = _BlockingRAG()
    app = _app(rag)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            ask_task = asyncio.create_task(
                client.post("/v1/ask", json={"question": "What is the rule?"})
            )
            try:
                started = await asyncio.to_thread(rag.started.wait, 2.0)
                assert started is True

                started_at = time.perf_counter()
                live = await asyncio.wait_for(
                    client.get("/health/live"), timeout=1.0
                )
                elapsed = time.perf_counter() - started_at
                assert live.status_code == 200
                assert elapsed < 1.0
            finally:
                rag.release.set()

            answer_response = await asyncio.wait_for(ask_task, timeout=5.0)
            assert answer_response.status_code == 200
            assert answer_response.json()["language"] == "ar"

    asyncio.run(scenario())
    assert rag.calls == 1


def test_cors_uses_explicit_allowlist_and_never_credentials() -> None:
    settings = _settings(api_cors_origins="https://app.example.com")
    with TestClient(_app(_MockRAG(), settings=settings)) as client:
        allowed = client.options(
            "/v1/ask",
            headers={
                "Origin": "https://app.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        blocked = client.options(
            "/v1/ask",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://app.example.com"
    assert "access-control-allow-credentials" not in allowed.headers
    assert "access-control-allow-origin" not in blocked.headers


def test_wildcard_cors_origin_is_refused() -> None:
    settings = _settings(api_cors_origins="*")
    with TestClient(_app(_MockRAG(), settings=settings)) as client:
        response = client.options(
            "/v1/ask",
            headers={
                "Origin": "https://anything.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert "access-control-allow-origin" not in response.headers
