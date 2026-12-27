"""Offline tests for the Groq JSON client (no live API calls)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import groq
import pytest
from pydantic import BaseModel, SecretStr

import src.rag.llm as llm_module
from src.rag.llm import GroqLLM, GroqRateLimitExceededError


class _Payload(BaseModel):
    value: str


class _FakeRateLimit(Exception):
    def __init__(
        self, message: str = "rate limited", *, retry_after: Any = None
    ) -> None:
        super().__init__(message)
        if retry_after is not None:
            self.retry_after = retry_after


def _settings(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "groq_api_key": SecretStr("test-groq-key"),
        "groq_model": "qwen/qwen3.8-27b",
        "groq_reasoning_effort": "low",
        "groq_max_retries": 1,
        "groq_timeout_seconds": 60.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _completion(payload: dict[str, Any]) -> SimpleNamespace:
    content = json.dumps(payload, ensure_ascii=False)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=10, completion_tokens=5, total_tokens=15
        ),
    )


class _FakeCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> Any:
        self.requests.append(request)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _install_fake_groq(
    monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]
) -> tuple[_FakeCompletions, list[dict[str, Any]]]:
    completions = _FakeCompletions(outcomes)
    client_kwargs: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> SimpleNamespace:
        client_kwargs.append(kwargs)
        return SimpleNamespace(chat=SimpleNamespace(completions=completions))

    monkeypatch.setattr(groq, "Groq", factory)
    return completions, client_kwargs


def _complete(llm: GroqLLM) -> _Payload:
    return llm.complete_json(
        system="system prompt",
        user="user prompt",
        response_model=_Payload,
        max_tokens=123,
    )


def _patch_retry(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr(
        llm_module, "time", SimpleNamespace(sleep=sleeps.append)
    )
    monkeypatch.setattr(llm_module, "GroqRateLimitError", _FakeRateLimit)
    return sleeps


def test_groq_client_uses_configured_api_key_and_validates_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completions, client_kwargs = _install_fake_groq(
        monkeypatch, [_completion({"value": "ok"})]
    )
    llm = GroqLLM(_settings())  # type: ignore[arg-type]

    result = _complete(llm)

    assert result == _Payload(value="ok")
    assert llm.last_usage == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    assert client_kwargs == [
        {"api_key": "test-groq-key", "timeout": 60.0, "max_retries": 0}
    ]
    assert len(completions.requests) == 1
    request = completions.requests[0]
    assert request["model"] == "qwen/qwen3.8-27b"
    assert request["temperature"] == 0.0
    assert request["max_tokens"] == 123
    assert request["response_format"] == {"type": "json_object"}
    assert request["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]


def test_rate_limit_retries_once_and_honors_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completions, client_kwargs = _install_fake_groq(
        monkeypatch,
        [_FakeRateLimit(retry_after=2), _completion({"value": "recovered"})],
    )
    sleeps = _patch_retry(monkeypatch)
    llm = GroqLLM(_settings(groq_max_retries=1))  # type: ignore[arg-type]

    result = _complete(llm)

    assert result == _Payload(value="recovered")
    assert len(completions.requests) == 2
    assert len(client_kwargs) == 2
    assert sleeps == [2.0]


def test_retry_after_is_capped_at_sixty_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_groq(
        monkeypatch,
        [_FakeRateLimit(retry_after="120"), _completion({"value": "ok"})],
    )
    sleeps = _patch_retry(monkeypatch)
    llm = GroqLLM(_settings(groq_max_retries=1))  # type: ignore[arg-type]

    assert _complete(llm) == _Payload(value="ok")
    assert sleeps == [60.0]


def test_exhausted_rate_limit_raises_api_error_after_one_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _FakeRateLimit()
    second = _FakeRateLimit()
    completions, _ = _install_fake_groq(monkeypatch, [first, second])
    sleeps = _patch_retry(monkeypatch)
    llm = GroqLLM(_settings(groq_max_retries=1))  # type: ignore[arg-type]

    with pytest.raises(GroqRateLimitExceededError) as exc_info:
        _complete(llm)

    error = exc_info.value
    assert error.attempts == 2
    assert error.last_error is second
    assert error.status_code == 429
    assert error.code == "groq_rate_limit"
    assert len(completions.requests) == 2
    assert len(sleeps) == 1
    assert 1.0 <= sleeps[0] <= 2.0


def test_zero_retries_raises_after_first_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completions, _ = _install_fake_groq(
        monkeypatch, [_FakeRateLimit(retry_after=5)]
    )
    sleeps = _patch_retry(monkeypatch)
    llm = GroqLLM(_settings(groq_max_retries=0))  # type: ignore[arg-type]

    with pytest.raises(GroqRateLimitExceededError) as exc_info:
        _complete(llm)

    assert exc_info.value.attempts == 1
    assert exc_info.value.status_code == 429
    assert len(completions.requests) == 1
    assert sleeps == []


def test_non_rate_limit_errors_are_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completions, _ = _install_fake_groq(
        monkeypatch, [RuntimeError("upstream failed")]
    )
    sleeps = _patch_retry(monkeypatch)
    llm = GroqLLM(_settings(groq_max_retries=2))  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="upstream failed"):
        _complete(llm)

    assert len(completions.requests) == 1
    assert sleeps == []
