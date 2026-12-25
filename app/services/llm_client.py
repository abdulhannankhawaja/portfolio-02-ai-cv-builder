"""Async multi-provider LLM client with timeouts, retries, fallback & JSON validation.

Design rationale:
  - Uses `httpx.AsyncClient` directly instead of heavy multi-SDK dependency trees,
    keeping Docker images slim for Render's 512 MB free tier and every retry,
    timeout, token count, and provider fallback fully transparent and explainable.
  - Supports 4 zero-cost / free-tier providers:
      1. Google AI Studio (Gemini REST API) — primary for extraction/interviewing/writing.
      2. Groq (OpenAI-compatible) — primary for independent Fact-Checker & Judge
         (cross-model independence reduces self-preference bias!).
      3. Cerebras (OpenAI-compatible) — high-throughput eval overflow.
      4. OpenRouter (`:free` models) — tertiary fallback.
  - Supports injecting a deterministic `mock_handler` so pytest tests and
    executed Jupyter notebooks can run at $0 with zero live API quota spend.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings


logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

LLMRole = Literal["fast", "writer", "verifier", "judge"]


class LLMServiceError(Exception):
    """Raised when all configured LLM providers fail or return invalid data."""

    def __init__(self, message: str, http_status: int = 503, error_code: str = "LLM_UNAVAILABLE") -> None:
        super().__init__(message)
        self.message = message
        self.http_status = http_status
        self.error_code = error_code


@dataclass
class LLMCallResult:
    """Metadata and raw text returned from one LLM call."""

    text: str
    provider: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0


# Signature for injectable mock handlers used in tests & notebooks:
# async def handler(role, system_prompt, user_prompt, schema_cls) -> dict | str | BaseModel
MockLLMHandler = Callable[[LLMRole, str, str, type[BaseModel]], Awaitable[Any]]


def extract_json_payload(raw_text: str) -> Any:
    """Extract and parse a JSON object cleanly from raw LLM text.

    Handles markdown ```json fences and brief leading/trailing commentary.
    """
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("LLM returned an empty response.")

    # Strip ```json ... ``` fences if present.
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.S | re.I)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: locate the outermost balanced JSON object.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise ValueError("Could not locate a valid JSON object in LLM response.")


class LLMClient:
    """Provider-agnostic async client with role-based routing and strict Pydantic validation."""

    def __init__(
        self,
        settings: Settings | None = None,
        mock_handler: MockLLMHandler | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.mock_handler = mock_handler

    def _provider_chain(self, role: LLMRole) -> list[tuple[str, str]]:
        """Return ordered `(provider, model)` candidates based on agent role.

        Notice `verifier` and `judge` intentionally prioritize **Groq** first so
        the Fact-Checker and evaluation Judge run on a different model family
        than the Gemini-backed WriterAgent.
        """
        s = self.settings
        candidates: dict[str, tuple[bool, str]] = {
            "gemini": (
                s.has_gemini,
                s.gemini_model_writer if role == "writer" else s.gemini_model_fast,
            ),
            "groq": (
                s.has_groq,
                s.groq_model_judge if role == "judge" else s.groq_model_verifier,
            ),
            "cerebras": (s.has_cerebras, s.cerebras_model_fallback),
            "openrouter": (s.has_openrouter, s.openrouter_model_fallback),
        }

        order = (
            ["groq", "cerebras", "gemini", "openrouter"]
            if role in {"verifier", "judge"}
            else ["gemini", "groq", "cerebras", "openrouter"]
        )
        return [(p, candidates[p][1]) for p in order if candidates[p][0]]

    async def _call_gemini(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> LLMCallResult:
        """Invoke Google AI Studio Gemini REST API with JSON response mode."""
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            f"?key={self.settings.gemini_api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            resp = await client.post(url, json=payload)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        if resp.status_code == 429:
            raise LLMServiceError("Gemini rate limit exceeded (429).", http_status=429, error_code="RATE_LIMITED")
        resp.raise_for_status()

        data = resp.json()
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text = "".join(p.get("text", "") for p in parts).strip()
        usage = data.get("usageMetadata") or {}
        return LLMCallResult(
            text=text,
            provider="gemini",
            model=model,
            tokens_in=int(usage.get("promptTokenCount", 0)),
            tokens_out=int(usage.get("candidatesTokenCount", 0)),
            latency_ms=latency_ms,
        )

    async def _call_openai_compat(
        self,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> LLMCallResult:
        """Invoke OpenAI-compatible chat-completions API (Groq, Cerebras, OpenRouter)."""
        url = base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=payload)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        if resp.status_code == 429:
            raise LLMServiceError(f"{provider} rate limit exceeded (429).", http_status=429, error_code="RATE_LIMITED")
        resp.raise_for_status()

        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        usage = data.get("usage") or {}
        return LLMCallResult(
            text=text,
            provider=provider,
            model=model,
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            latency_ms=latency_ms,
        )

    async def _dispatch_provider(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> LLMCallResult:
        if provider == "gemini":
            return await self._call_gemini(model, system_prompt, user_prompt, temperature)
        if provider == "groq":
            return await self._call_openai_compat(
                "groq",
                "https://api.groq.com/openai/v1",
                self.settings.groq_api_key,
                model,
                system_prompt,
                user_prompt,
                temperature,
            )
        if provider == "cerebras":
            return await self._call_openai_compat(
                "cerebras",
                "https://api.cerebras.ai/v1",
                self.settings.cerebras_api_key,
                model,
                system_prompt,
                user_prompt,
                temperature,
            )
        if provider == "openrouter":
            return await self._call_openai_compat(
                "openrouter",
                "https://openrouter.ai/api/v1",
                self.settings.openrouter_api_key,
                model,
                system_prompt,
                user_prompt,
                temperature,
            )
        raise LLMServiceError(f"Unknown LLM provider: {provider}")

    async def generate_structured(
        self,
        *,
        role: LLMRole,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
        temperature: float = 0.1,
    ) -> tuple[T, LLMCallResult]:
        """Generate a response validated strictly against `schema_cls` (Pydantic v2).

        Retries transient failures with exponential backoff and falls back across
        configured free providers automatically. Also performs one self-repair
        retry if a provider returns malformed JSON or a Pydantic validation error.
        """
        # Injectable mock mode for deterministic unit tests and Notebook 02.
        if self.mock_handler is not None:
            t0 = time.perf_counter()
            raw = await self.mock_handler(role, system_prompt, user_prompt, schema_cls)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            if isinstance(raw, schema_cls):
                parsed = raw
                text = parsed.model_dump_json()
            elif isinstance(raw, dict):
                parsed = schema_cls.model_validate(raw)
                text = parsed.model_dump_json()
            else:
                text = str(raw)
                parsed = schema_cls.model_validate(extract_json_payload(text))
            meta = LLMCallResult(
                text=text,
                provider="mock",
                model=f"mock-{role}",
                tokens_in=max(1, len(user_prompt) // 4),
                tokens_out=max(1, len(text) // 4),
                latency_ms=latency_ms,
            )
            return parsed, meta

        chain = self._provider_chain(role)
        if not chain:
            raise LLMServiceError(
                "No LLM API keys are configured. Add GEMINI_API_KEY and/or GROQ_API_KEY to your .env file.",
                http_status=503,
                error_code="LLM_NOT_CONFIGURED",
            )

        schema_hint = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
        full_system = (
            f"{system_prompt}\n\n"
            "Return ONLY a single valid JSON object matching this exact JSON Schema (no markdown fences, no commentary):\n"
            f"{schema_hint}"
        )

        last_err: Exception | None = None
        saw_429 = False

        for provider, model in chain:
            current_user_prompt = user_prompt
            for attempt in range(self.settings.llm_max_retries + 1):
                try:
                    result = await self._dispatch_provider(
                        provider, model, full_system, current_user_prompt, temperature
                    )
                    payload = extract_json_payload(result.text)
                    parsed = schema_cls.model_validate(payload)
                    return parsed, result
                except (ValueError, ValidationError, json.JSONDecodeError) as exc:
                    last_err = exc
                    logger.warning(
                        "llm_schema_retry provider=%s model=%s attempt=%d err=%s",
                        provider, model, attempt + 1, type(exc).__name__,
                    )
                    current_user_prompt = (
                        f"{user_prompt}\n\n"
                        f"[FORMAT CORRECTION]: Your previous output failed JSON/schema validation ({exc}). "
                        "Reply with ONLY a corrected valid JSON object matching the schema."
                    )
                except LLMServiceError as exc:
                    last_err = exc
                    if exc.http_status == 429:
                        saw_429 = True
                        break  # Immediately move to the next free provider bucket.
                except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.RequestError) as exc:
                    last_err = exc
                    logger.warning(
                        "llm_transport_retry provider=%s model=%s attempt=%d err=%s",
                        provider, model, attempt + 1, type(exc).__name__,
                    )
                    if attempt < self.settings.llm_max_retries:
                        await asyncio.sleep(min(4.0, 0.75 * (2**attempt)))

        logger.error("llm_all_providers_failed role=%s err=%s", role, type(last_err).__name__)
        if saw_429 and isinstance(last_err, LLMServiceError) and last_err.http_status == 429:
            raise LLMServiceError(
                "All configured free LLM providers hit rate limits (429). Please retry shortly.",
                http_status=429,
                error_code="RATE_LIMITED",
            )
        raise LLMServiceError(
            "LLM service is temporarily unavailable or timed out. Your session progress is saved; please retry.",
            http_status=503,
            error_code="LLM_UNAVAILABLE",
        )

    async def check_prompt_guard(self, text: str) -> tuple[bool, str]:
        """Optional Layer-2 Groq Prompt Guard check (`meta-llama/llama-prompt-guard-2-86m`).

        Returns `(is_safe, reason)`. Fails open cleanly with logging if Groq is not
        configured, because deterministic Layer-1 guardrails always run first.
        """
        if self.mock_handler is not None or not self.settings.has_groq:
            return True, "skipped_layer2"

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.groq_model_guard,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": text[:1500]}],
        }
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                return True, f"layer2_http_{resp.status_code}"
            content = (((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            # Prompt Guard returns a risk score string (0.0 benign -> 1.0 injection).
            try:
                score = float(content)
                if score >= 0.85:
                    return False, f"prompt_guard_score_{score:.2f}"
            except ValueError:
                if "INJECTION" in content.upper() or "MALICIOUS" in content.upper():
                    return False, "prompt_guard_flagged"
            return True, "layer2_clean"
        except Exception as exc:
            logger.warning("prompt_guard_error err=%s", type(exc).__name__)
            return True, "layer2_error"
