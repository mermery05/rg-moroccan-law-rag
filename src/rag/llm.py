"""Groq JSON-mode client with Pydantic validation and Langfuse generation logs."""

from __future__ import annotations

import json
import random
import re
import time
from typing import TypeVar

from groq import APITimeoutError as GroqTimeoutError
from groq import RateLimitError as GroqRateLimitError
from pydantic import BaseModel, ValidationError

from src.config import Settings, secret_value
from src.api.errors import APIError
from src.rag.tracing import observe, update_generation

T = TypeVar("T", bound=BaseModel)
_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class LLMError(RuntimeError):
    pass


class GroqRateLimitExceededError(APIError):
    """Raised when Groq rate limit is exhausted after retries.

    This is caught by the API exception handler and returned as HTTP 429.
    """
    def __init__(self, attempts: int, last_error: GroqRateLimitError | None = None) -> None:
        self.attempts = attempts
        self.last_error = last_error
        msg = f"Groq rate limit exceeded after {attempts} attempt{'s' if attempts > 1 else ''}."
        super().__init__(
            status_code=429,
            code="groq_rate_limit",
            message=msg,
        )


def _should_retry(e: Exception) -> bool:
    """Determine if an exception is retryable (transient only)."""
    return isinstance(e, GroqRateLimitError)


def _compute_backoff_delay(attempt: int, base: float = 1.0, max_wait: float = 30.0, jitter: bool = True) -> float:
    """Compute exponential backoff delay with optional jitter.

    wait = min(base * 2^(attempt-1) + jitter, max_wait)
    """
    delay = base * (2 ** (attempt - 1))
    if jitter:
        delay += random.uniform(0, 1)  # add up to 1 second of jitter
    return min(delay, max_wait)


class GroqLLM:
    def __init__(self, settings: Settings) -> None:
        api_key = secret_value(settings.groq_api_key)
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not configured. Add it to .env.")
        self._api_key = api_key
        self._model = settings.groq_model
        self._reasoning_effort = (
            settings.groq_reasoning_effort
            if "gpt-oss" in self._model.casefold()
            else None
        )
        self._max_retries = settings.groq_max_retries
        self._timeout = settings.groq_timeout_seconds
        # Populated after each successful API response; used by the live
        # evaluator for exact token accounting and ITPM pacing.
        self.last_usage: dict[str, int] | None = None

    def _call_groq(self, request: dict) -> Any:
        """Make a single Groq API call. Retry-layer handles retries."""
        from groq import Groq

        client = Groq(
            api_key=self._api_key,
            timeout=self._timeout,
            max_retries=0,  # we manage retries ourselves
        )
        return client.chat.completions.create(**request)

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        response_model: type[T],
        max_tokens: int,
    ) -> T:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        request: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self._reasoning_effort:
            request["reasoning_effort"] = self._reasoning_effort

        # Track the node/context for logging purposes
        node_context = f"model={self._model}"
        self.last_usage = None

        last_error: GroqRateLimitError | None = None
        # One initial call + up to _max_retries retries.
        max_total = max(1, self._max_retries + 1)
        completion: Any = None
        succeeded = False

        for attempt in range(1, max_total + 1):
            try:
                completion = self._call_groq(request)
                succeeded = True
                break
            except GroqRateLimitError as exc:
                last_error = exc
                if attempt >= max_total:
                    break
                retry_after = getattr(exc, "retry_after", None)
                delay: float | None = None
                if retry_after is not None:
                    try:
                        delay = min(
                            60.0, max(0.0, float(retry_after))
                        )
                    except (TypeError, ValueError):
                        delay = None
                time.sleep(
                    _compute_backoff_delay(attempt)
                    if delay is None
                    else delay
                )
            # Non-rate-limit errors are not retryable and propagate immediately.

        if not succeeded:
            raise GroqRateLimitExceededError(
                attempts=max_total, last_error=last_error
            )

        usage = completion.usage
        self.last_usage = {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }

        # --- process the successful response ---
        raw_content = ""
        if completion.choices:
            message = completion.choices[0].message
            raw_content = (message.content or "").strip() if message else ""
        if not raw_content:
            raise LLMError("Groq returned an empty response.")

        text = _CODE_FENCE.sub("", raw_content).strip()
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]

        model_parameters: dict[str, object] = {
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        if self._reasoning_effort:
            model_parameters["reasoning_effort"] = self._reasoning_effort
        update_generation(
            model=self._model,
            input=messages,
            output=raw_content,
            model_parameters=model_parameters,
            usage_details={
                "input": self.last_usage["prompt_tokens"],
                "output": self.last_usage["completion_tokens"],
                "total": self.last_usage["total_tokens"],
            },
        )

        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError("Groq did not return valid JSON.") from exc
        try:
            return response_model.model_validate(payload)
        except ValidationError as exc:
            raise LLMError(
                f"Groq response did not match {response_model.__name__}."
            ) from exc