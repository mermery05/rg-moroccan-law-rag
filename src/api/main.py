"""FastAPI application exposing the existing Moroccan legal RAG graph."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from groq import APITimeoutError as GroqTimeoutError
from groq import RateLimitError as GroqRateLimitError
from pydantic import ValidationError
from qdrant_client.http.exceptions import (
    ApiException,
    ResponseHandlingException,
    UnexpectedResponse,
)
from starlette.concurrency import run_in_threadpool

from src.api.auth import require_api_key
from src.api.errors import (
    APIError,
    ConfigurationError,
    ReadinessError,
    error_body,
    register_exception_handlers,
)
from src.api.runtime import RAGRuntime
from src.api.schemas import (
    AskRequest,
    AskResponse,
    LiveResponse,
    ReadinessChecks,
    ReadyResponse,
)
from src.config import get_settings

logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

# The interface is served by the same origin as the API, so it needs no CORS
# entry. The CSP forbids inline script/style and third-party requests because
# all frontend code is local, static, and plain-text rendered.
FRONTEND_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self'; "
        "img-src 'self' data:; "
        "font-src 'self'; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "form-action 'self'; "
        "frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}

QDRANT_ERRORS = (
    ApiException,
    ResponseHandlingException,
    UnexpectedResponse,
)


class FrontendStaticFiles(StaticFiles):
    """Serve versioned local assets with security and cache headers."""

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        for name, value in FRONTEND_SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        response.headers.setdefault("Cache-Control", "public, max-age=3600")
        return response


def _frontend_file(filename: str, *, cache_control: str) -> FileResponse | Response:
    path = FRONTEND_DIR / filename
    if not path.is_file():
        logger.error("Frontend asset is missing: %s", path)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "The frontend asset is unavailable.",
                }
            },
        )
    response = FileResponse(path)
    for name, value in FRONTEND_SECURITY_HEADERS.items():
        response.headers[name] = value
    response.headers["Cache-Control"] = cache_control
    return response


def _cors_origins(settings: Any | None) -> tuple[str, ...]:
    if settings is None:
        return ()
    raw = getattr(settings, "api_cors_origins", "") or ""
    origins = tuple(
        origin.strip().rstrip("/")
        for origin in str(raw).split(",")
        if origin.strip()
    )
    if "*" in origins:
        logger.warning("Refusing to enable CORS with a wildcard origin.")
        return ()
    return origins


def _startup_settings(settings: Any | None) -> Any | None:
    if settings is not None:
        return settings
    try:
        return get_settings()
    except Exception:
        logger.warning(
            "Settings are unavailable at startup; CORS is disabled. "
            "Requests will report a configuration error.",
            exc_info=True,
        )
        return None


def _run_rag(
    runtime: RAGRuntime,
    question: str,
    user_perspective: str | None = None,
) -> Any:
    if user_perspective:
        return runtime.rag.answer(
            question, user_perspective=user_perspective
        )
    return runtime.rag.answer(question)


def _run_readiness(runtime: RAGRuntime) -> Mapping[str, str]:
    return runtime.check_readiness()


def create_app(
    *,
    settings: Any | None = None,
    rag_service: Any | None = None,
    qdrant_client_factory: Callable[[Any], Any] | None = None,
) -> FastAPI:
    """Build the API without initializing RAG, embeddings, Qdrant, or Groq."""
    app = FastAPI(
        title="Moroccan Legal RAG API",
        version="1.0.0",
        description=(
            "Grounded answers from official Moroccan legal texts. "
            "Responses follow the grounded LangGraph answer contract."
        ),
    )
    app.state.runtime = RAGRuntime(
        settings=settings,
        rag_service=rag_service,
        qdrant_client_factory=qdrant_client_factory,
    )
    register_exception_handlers(app)

    startup_settings = _startup_settings(settings)
    origins = _cors_origins(startup_settings)
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.middleware("http")
    async def _request_timing(request: Request, call_next: Callable[..., Any]) -> Any:
        started_at = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        logger.info(
            "%s %s -> %s in %d ms",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.get("/health/live", response_model=LiveResponse)
    async def health_live() -> LiveResponse:
        return LiveResponse()

    @app.get(
        "/health/ready",
        response_model=ReadyResponse,
        responses={503: {"description": "A required dependency is unavailable."}},
    )
    async def health_ready(request: Request) -> ReadyResponse | JSONResponse:
        runtime: RAGRuntime = request.app.state.runtime
        try:
            settings = runtime.settings
            timeout = float(
                getattr(settings, "api_readiness_timeout_seconds", 5.0)
            )
            checks = await asyncio.wait_for(
                run_in_threadpool(_run_readiness, runtime),
                timeout=timeout,
            )
        except ConfigurationError:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "checks": {
                        "configuration": "failed",
                        "qdrant": "skipped",
                        "collection": "skipped",
                    },
                    "error": error_body(
                        "configuration_error",
                        "The API is not configured.",
                    )["error"],
                },
            )
        except ReadinessError as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "checks": exc.checks,
                    "error": error_body(exc.code, exc.message)["error"],
                },
            )
        except TimeoutError:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "checks": {
                        "configuration": "ok",
                        "qdrant": "timeout",
                        "collection": "unknown",
                    },
                    "error": error_body(
                        "qdrant_timeout",
                        "The Qdrant readiness check timed out.",
                    )["error"],
                },
            )
        except QDRANT_ERRORS:
            logger.warning("Qdrant readiness check failed.", exc_info=True)
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "checks": {
                        "configuration": "ok",
                        "qdrant": "unavailable",
                        "collection": "unknown",
                    },
                    "error": error_body(
                        "qdrant_unavailable",
                        "Qdrant is unavailable.",
                    )["error"],
                },
            )
        except Exception:
            logger.exception("Unexpected readiness failure.")
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "checks": {
                        "configuration": "unknown",
                        "qdrant": "unknown",
                        "collection": "unknown",
                    },
                    "error": error_body(
                        "not_ready",
                        "A required dependency is unavailable.",
                    )["error"],
                },
            )
        return ReadyResponse(checks=ReadinessChecks(**dict(checks)))

    @app.post(
        "/v1/ask",
        response_model=AskResponse,
        dependencies=[Depends(require_api_key)],
        responses={
            401: {"description": "Missing or invalid bearer token."},
            422: {"description": "Invalid request body."},
            429: {"description": "Groq rate limit reached."},
            502: {"description": "The graph returned a malformed result."},
            503: {"description": "Configuration or Qdrant unavailable."},
            504: {"description": "The request or Groq call timed out."},
        },
    )
    async def ask(payload: AskRequest, request: Request) -> AskResponse:
        runtime: RAGRuntime = request.app.state.runtime
        started_at = time.perf_counter()
        try:
            settings = runtime.settings
            timeout = float(
                getattr(settings, "api_request_timeout_seconds", 300.0)
            )
            result = await asyncio.wait_for(
                run_in_threadpool(
                    _run_rag,
                    runtime,
                    payload.question,
                    payload.user_perspective,
                ),
                timeout=timeout,
            )
        except TimeoutError as exc:
            raise APIError(
                504,
                "request_timeout",
                "The request exceeded the configured deadline.",
            ) from exc
        except ConfigurationError as exc:
            raise APIError(
                503,
                "configuration_error",
                "The API is not configured.",
            ) from exc
        except GroqTimeoutError as exc:
            raise APIError(
                504,
                "groq_timeout",
                "The language model request timed out.",
            ) from exc
        except GroqRateLimitError as exc:
            raise APIError(
                429,
                "groq_rate_limit",
                "The language model rate limit was reached. Try again later.",
            ) from exc
        except QDRANT_ERRORS as exc:
            logger.warning("Qdrant request failed.", exc_info=True)
            raise APIError(
                503,
                "qdrant_unavailable",
                "The legal text index is unavailable.",
            ) from exc
        except APIError:
            raise
        except Exception as exc:
            logger.exception("Unexpected error while answering a question.")
            raise APIError(
                500,
                "internal_error",
                "An unexpected internal error occurred.",
            ) from exc

        try:
            response = AskResponse.model_validate(result)
        except (ValidationError, TypeError, ValueError) as exc:
            logger.warning(
                "Graph returned a malformed result of type %s.",
                type(result).__name__,
            )
            raise APIError(
                502,
                "malformed_graph_result",
                "The answer service returned an invalid response.",
            ) from exc

        logger.info(
            "Answered question in %d ms (graph latency %d ms).",
            int((time.perf_counter() - started_at) * 1000),
            response.latency_ms,
        )
        return response

    @app.get("/", include_in_schema=False)
    async def frontend_index() -> Response:
        return _frontend_file("index.html", cache_control="no-cache")

    @app.get("/index.html", include_in_schema=False)
    async def frontend_index_alias() -> Response:
        return _frontend_file("index.html", cache_control="no-cache")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    if not FRONTEND_DIR.is_dir():
        logger.error("Frontend directory is missing: %s", FRONTEND_DIR)
    else:
        # Mounted last so the explicit API routes above always take precedence.
        app.mount(
            "/static",
            FrontendStaticFiles(directory=FRONTEND_DIR),
            name="static",
        )

    return app


app = create_app()
