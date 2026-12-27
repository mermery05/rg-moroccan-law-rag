"""Phase 6 tests: the static frontend served by the existing FastAPI app."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.main import FRONTEND_DIR, create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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
        "qdrant_api_key": None,
        "qdrant_collection": "test_collection",
        "hf_embedding_dim": 384,
        "hf_embedding_model": "intfloat/multilingual-e5-small",
        "groq_api_key": SecretStr("test-groq-key"),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _citation() -> dict[str, Any]:
    return {
        "article_number": "366",
        "citation_label": "المادة 366",
        "law_name_ar": "مدونة الشغل",
        "law_name_fr": "Code du Travail",
        "source_file": "code_travail.pdf",
        "page_start": 64,
        "page_end": 65,
        "provision_scope": "main",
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
    def __init__(self, result: dict[str, Any] | None = None) -> None:
        self.result = result if result is not None else _result()
        self.calls: list[str] = []

    def answer(self, question: str) -> dict[str, Any]:
        self.calls.append(question)
        return json.loads(json.dumps(self.result, ensure_ascii=False))


def _app(rag: Any, *, settings: Any | None = None) -> Any:
    return create_app(settings=settings or _settings(), rag_service=rag)


def _frontend_text(file_name: str) -> str:
    return (FRONTEND_DIR / file_name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Page and asset delivery
# ---------------------------------------------------------------------------


def test_frontend_index_is_served_with_security_headers() -> None:
    with TestClient(_app(_MockRAG())) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-frame-options"] == "DENY"
    csp = response.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    assert "object-src 'none'" in csp
    assert "frame-ancestors 'none'" in csp
    assert response.text.startswith("<!DOCTYPE html>")
    assert 'id="askForm"' in response.text
    assert 'id="questionInput"' in response.text
    assert 'id="submitButton"' in response.text


def test_frontend_has_required_content_and_locale_support() -> None:
    with TestClient(_app(_MockRAG())) as client:
        response = client.get("/")

    html = response.text
    assert "Moroccan Legal Assistant" in html
    assert 'lang="en"' in html
    assert 'dir="ltr"' in html
    assert 'href="/static/app.css?v=2"' in html
    assert 'src="/static/app.js?v=2"' in html
    assert 'id="perspectiveSelect"' in html
    assert 'maxlength="1000"' in html
    assert 'dir="auto"' in html
    # UI language switcher covers English, French, and Arabic.
    for language in ("en", "fr", "ar"):
        assert f'data-ui-lang="{language}"' in html
    # Arabic/English/French labels are all present in the interface catalog.
    assert "سؤالك القانوني" in (_frontend_text("app.js"))
    assert "Votre question juridique" in _frontend_text("app.js")
    assert "Your legal question" in _frontend_text("app.js")


def test_frontend_index_alias_and_favicon() -> None:
    with TestClient(_app(_MockRAG())) as client:
        alias = client.get("/index.html")
        icon = client.get("/favicon.ico")

    assert alias.status_code == 200
    assert alias.headers["content-type"].startswith("text/html")
    assert icon.status_code == 204


def test_static_assets_are_served_with_correct_types_and_cache_headers() -> None:
    with TestClient(_app(_MockRAG())) as client:
        css = client.get("/static/app.css")
        javascript = client.get("/static/app.js")

    assert css.status_code == 200
    assert css.headers["content-type"].startswith("text/css")
    assert css.headers["cache-control"] == "public, max-age=3600"
    assert css.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" in css.headers

    assert javascript.status_code == 200
    assert javascript.headers["content-type"].startswith("text/javascript")
    assert javascript.headers["cache-control"] == "public, max-age=3600"
    assert "content-security-policy" in javascript.headers
    assert "cache-control" in css.headers


def test_static_mount_does_not_expose_server_files() -> None:
    with TestClient(_app(_MockRAG())) as client:
        missing = client.get("/static/not-a-real-asset.js")
        python_source = client.get("/static/main.py")
        traversal = client.get("/static/..%2Fmain.py")

    assert missing.status_code == 404
    assert python_source.status_code == 404
    assert traversal.status_code == 404
    assert "def create_app" not in missing.text
    assert "FRONTEND_SECURITY_HEADERS" not in python_source.text


def test_css_supports_rtl_and_arabic_typography() -> None:
    css = _frontend_text("app.css")
    assert '[dir="rtl"]' in css
    assert "--font-arabic" in css
    assert "Noto Naskh Arabic" in css
    assert "unicode-bidi" in css
    assert "@media (max-width: 760px)" in css
    assert "prefers-reduced-motion" in css


def test_javascript_contract_and_secret_safety() -> None:
    javascript = _frontend_text("app.js")

    # Only the existing endpoint is called, with one POST per submission.
    assert "fetch(\"/v1/ask\"" in javascript
    assert "POST" in javascript
    assert "application/json" in javascript
    assert "/v1/" in javascript
    assert javascript.count("fetch(") == 1

    # No credentials, no browser storage of secrets, no retry loops.
    assert "Authorization" not in javascript
    assert "GROQ_API_KEY" not in javascript
    assert "QDRANT_API_KEY" not in javascript
    assert "API_ACCESS_KEY" not in javascript
    assert "sessionStorage" not in javascript
    assert "localStorage" in javascript
    assert "moroccan-legal-assistant.ui-language" in javascript
    assert "setInterval" in javascript
    assert "setTimeout(" not in javascript

    # Required error statuses each map to a friendly, distinct message.
    for status in ("401", "429", "502", "503", "504"):
        assert f'{status}: "' in javascript
    for key in (
        "authRequired",
        "rateLimited",
        "malformedAnswer",
        "serverUnavailable",
        "requestTimeout",
        "networkError",
        "offline",
    ):
        assert key in javascript

    # Required response fields are rendered.
    for field in (
        "answer",
        "official_arabic_excerpt",
        "citations",
        "language",
        "latency_ms",
        "confidence_score",
    ):
        assert field in javascript
    # Required citation fields are rendered.
    for field in (
        "citation_label",
        "law_name_ar",
        "law_name_fr",
        "source_file",
        "page_start",
        "page_end",
        "provision_scope",
    ):
        assert field in javascript

    # Legal text is inserted as text, never as markup.
    assert "textContent" in javascript
    assert "innerHTML" not in javascript


def test_frontend_html_has_no_inline_script_or_style_or_external_assets() -> None:
    html = _frontend_text("index.html").lower()

    assert "<style" not in html
    assert "<script>" not in html
    assert "javascript:" not in html
    assert "onclick=" not in html
    assert "https://" not in html
    assert "http://" not in html
    assert "googleapis" not in html
    assert "cdn." not in html


def test_page_does_not_leak_configuration_values() -> None:
    settings = _settings(
        api_access_key=SecretStr("local-test-access-key"),
        groq_api_key=SecretStr("gsk_live_secret_value"),
        qdrant_api_key=SecretStr("qdrant-secret-value"),
        qdrant_url="http://127.0.0.1:6333",
    )
    with TestClient(_app(_MockRAG(), settings=settings)) as client:
        page = client.get("/")
        script = client.get("/static/app.js")
        css = client.get("/static/app.css")

    combined = page.text + script.text + css.text
    assert "local-test-access-key" not in combined
    assert "gsk_live_secret_value" not in combined
    assert "qdrant-secret-value" not in combined
    assert "API_ACCESS_KEY" not in combined
    assert "GROQ_API_KEY" not in combined
    assert "QDRANT_API_KEY" not in combined


# ---------------------------------------------------------------------------
# API behavior remains unchanged
# ---------------------------------------------------------------------------


def test_page_and_api_share_origin_without_cors_changes() -> None:
    settings = _settings(api_cors_origins="https://frontend.example.com")
    with TestClient(_app(_MockRAG(), settings=settings)) as client:
        page = client.get("/")
        allowed = client.options(
            "/v1/ask",
            headers={
                "Origin": "https://frontend.example.com",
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

    assert page.status_code == 200
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://frontend.example.com"
    assert "access-control-allow-credentials" not in allowed.headers
    assert "access-control-allow-origin" not in blocked.headers


def test_api_contract_unchanged_when_frontend_is_mounted() -> None:
    rag = _MockRAG()
    with TestClient(_app(rag)) as client:
        response = client.post(
            "/v1/ask", json={"question": "ما هي المدة القانونية لأداء الأجر؟"}
        )
        page = client.get("/")

    assert page.status_code == 200
    assert response.status_code == 200
    body = response.json()
    assert set(body) == ANSWER_KEYS
    assert body["language"] == "ar"
    assert body["citations"][0]["citation_label"] == "المادة 366"
    assert rag.calls == ["ما هي المدة القانونية لأداء الأجر؟"]


def test_auth_is_enforced_for_api_even_when_page_is_public() -> None:
    rag = _MockRAG()
    settings = _settings(api_access_key=SecretStr("local-developer-key"))
    with TestClient(_app(rag, settings=settings)) as client:
        page = client.get("/")
        missing = client.post("/v1/ask", json={"question": "What is the rule?"})
        wrong = client.post(
            "/v1/ask",
            json={"question": "What is the rule?"},
            headers={"Authorization": "Bearer wrong-key"},
        )
        success = client.post(
            "/v1/ask",
            json={"question": "What is the rule?"},
            headers={"Authorization": "Bearer local-developer-key"},
        )

    assert page.status_code == 200
    assert "local-developer-key" not in page.text
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "authentication_required"
    assert missing.headers["www-authenticate"] == "Bearer"
    assert wrong.status_code == 401
    assert wrong.json()["error"]["code"] == "invalid_token"
    assert success.status_code == 200
    assert rag.calls == ["What is the rule?"]


def test_frontend_errors_do_not_expose_internal_details() -> None:
    class _FailingRAG:
        def answer(self, question: str) -> dict[str, Any]:
            raise RuntimeError("secret internal detail")

    with TestClient(_app(_FailingRAG())) as client:
        response = client.post("/v1/ask", json={"question": "What is the rule?"})

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret internal detail" not in response.text


# ---------------------------------------------------------------------------
# Optional jsdom behavior checks (skipped when Node or jsdom is unavailable)
# ---------------------------------------------------------------------------


def _jsdom_path() -> str | None:
    explicit = os.environ.get("MLA_JSDOM_PATH")
    candidates = [explicit] if explicit else []
    candidates.append(str(Path(os.environ.get("TEMP", "")) / "opencode" / "mla-jsdom"))
    for candidate in candidates:
        if candidate and (Path(candidate) / "node_modules" / "jsdom").is_dir():
            return candidate
    return None


@pytest.mark.skipif(
    shutil.which("node") is None or _jsdom_path() is None,
    reason="Node.js and jsdom are required for frontend behavior checks.",
)
def test_javascript_ui_behavior_with_jsdom() -> None:
    harness = PROJECT_ROOT / "tests" / "frontend" / "ui_checks.mjs"
    environment = dict(os.environ)
    environment["MLA_JSDOM_PATH"] = _jsdom_path() or ""

    completed = subprocess.run(
        ["node", str(harness)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
        env=environment,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads(completed.stdout)
    assert report["total"] >= 100
    assert report["failures"] == []
    assert report["passed"] == report["total"]
