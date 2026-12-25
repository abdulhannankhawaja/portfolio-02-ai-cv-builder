"""Unit tests for LLMClient JSON parsing, provider routing, fallback, and telemetry masking."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from app.config import Settings
from app.services.llm_client import LLMCallResult, LLMClient, LLMServiceError, extract_json_payload
from app.services.telemetry import TelemetryRecorder


class _SampleOut(BaseModel):
    role: str
    score: int


def test_extract_json_payload_handles_fences_and_commentary() -> None:
    raw = "Sure! Here is the result:\n```json\n{\"role\": \"Backend\", \"score\": 82}\n```\nHope this helps."
    assert extract_json_payload(raw) == {"role": "Backend", "score": 82}

    raw_bare = "Result -> {\"role\": \"Data\", \"score\": 75} done"
    assert extract_json_payload(raw_bare) == {"role": "Data", "score": 75}


def test_verifier_and_judge_prioritize_groq_for_cross_model_independence() -> None:
    settings = Settings(
        gemini_api_key="AIzaSyFakeKeyForRoutingTest1234567890",
        groq_api_key="gsk_FakeGroqKeyForRoutingTest1234567890",
        cerebras_api_key="csk-FakeCerebrasKeyForRoutingTest123456",
    )
    client = LLMClient(settings=settings)
    writer_chain = [p for p, _ in client._provider_chain("writer")]
    verifier_chain = [p for p, _ in client._provider_chain("verifier")]
    judge_chain = [p for p, _ in client._provider_chain("judge")]
    assert writer_chain[0] == "gemini"
    assert verifier_chain[0] == "groq"
    assert judge_chain[0] == "groq"


async def test_fallback_from_gemini_429_to_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        gemini_api_key="AIzaSyFakeKeyForRoutingTest1234567890",
        groq_api_key="gsk_FakeGroqKeyForRoutingTest1234567890",
        llm_max_retries=0,
    )
    client = LLMClient(settings=settings)
    calls: list[str] = []

    async def fake_dispatch(provider, model, system_prompt, user_prompt, temperature):
        calls.append(provider)
        if provider == "gemini":
            raise LLMServiceError("429", http_status=429, error_code="RATE_LIMITED")
        return LLMCallResult(
            text='{"role": "Backend", "score": 90}',
            provider=provider,
            model=model,
            tokens_in=10,
            tokens_out=5,
            latency_ms=12,
        )

    monkeypatch.setattr(client, "_dispatch_provider", fake_dispatch)
    parsed, meta = await client.generate_structured(
        role="fast",
        system_prompt="sys",
        user_prompt="usr",
        schema_cls=_SampleOut,
    )
    assert calls == ["gemini", "groq"]
    assert parsed.role == "Backend"
    assert meta.provider == "groq"


async def test_malformed_json_triggers_self_repair_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        gemini_api_key="AIzaSyFakeKeyForRoutingTest1234567890",
        llm_max_retries=1,
    )
    client = LLMClient(settings=settings)
    seen = 0

    async def fake_dispatch(provider, model, system_prompt, user_prompt, temperature):
        nonlocal seen
        seen += 1
        if seen == 1:
            return LLMCallResult(text="not json at all", provider="gemini", model="m")
        return LLMCallResult(text='{"role": "ML", "score": 88}', provider="gemini", model="m")

    monkeypatch.setattr(client, "_dispatch_provider", fake_dispatch)
    parsed, _ = await client.generate_structured(
        role="fast",
        system_prompt="sys",
        user_prompt="usr",
        schema_cls=_SampleOut,
    )
    assert seen == 2
    assert parsed.score == 88


async def test_missing_keys_raises_503() -> None:
    settings = Settings(gemini_api_key="", groq_api_key="", cerebras_api_key="", openrouter_api_key="")
    client = LLMClient(settings=settings)
    with pytest.raises(LLMServiceError) as exc:
        await client.generate_structured(
            role="fast",
            system_prompt="sys",
            user_prompt="usr",
            schema_cls=_SampleOut,
        )
    assert exc.value.http_status == 503


def test_telemetry_masks_pii_and_secrets() -> None:
    rec = TelemetryRecorder(session_id="sess-1", path="build_from_scratch")
    ev = rec.record(
        "WriterAgent",
        "draft",
        "Drafted CV for alice@example.com with key gsk_abcdefghijklmnopqrstuvwxyz1234567890",
        details={"phone": "+92 300 1234567"},
    )
    assert "alice@example.com" not in ev.decision
    assert "gsk_" not in ev.decision
    assert "1234567" not in ev.details["phone"]
