"""Privacy-safe telemetry, Langfuse trace export, and per-agent event collection.

Every outgoing Langfuse span/event passes through `redact_pii()` before leaving
the process so raw emails, phone numbers, API keys, and secrets are never traced.
When Langfuse keys are not configured, tracing gracefully becomes a no-op while
in-memory / DB telemetry events continue recording p50/p95 latency, tokens, and
error rates.
"""

from __future__ import annotations

import base64
import logging
import uuid
from typing import Any

import httpx

from app.config import get_settings
from app.guardrails import redact_pii
from app.schemas import AgentActivityEvent, utc_now_iso


logger = logging.getLogger(__name__)


def _mask_obj(value: Any) -> Any:
    """Recursively mask PII and secrets inside dicts/lists/strings before tracing."""
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, list):
        return [_mask_obj(v) for v in value]
    if isinstance(value, dict):
        return {k: _mask_obj(v) for k, v in value.items()}
    return value


class TelemetryRecorder:
    """Collects per-agent activity events and optionally ships masked spans to Langfuse."""

    def __init__(self, session_id: str | None = None, path: str = "unknown") -> None:
        self.session_id = session_id or str(uuid.uuid4())
        self.path = path
        self.events: list[AgentActivityEvent] = []

    def record(
        self,
        agent_name: str,
        step: str,
        decision: str,
        *,
        status: str = "ok",
        latency_ms: int = 0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        model_used: str = "",
        details: dict[str, Any] | None = None,
    ) -> AgentActivityEvent:
        """Append a sanitized `AgentActivityEvent` and log metadata only."""
        safe_details = _mask_obj(details or {})
        event = AgentActivityEvent(
            agent_name=agent_name,
            step=step,
            decision=redact_pii(decision),
            status=status,  # type: ignore[arg-type]
            latency_ms=max(0, int(latency_ms)),
            tokens_in=max(0, int(tokens_in)),
            tokens_out=max(0, int(tokens_out)),
            model_used=model_used,
            details=safe_details,
        )
        self.events.append(event)
        logger.info(
            "agent_step session=%s path=%s agent=%s step=%s status=%s latency_ms=%d tokens_in=%d tokens_out=%d model=%s",
            self.session_id,
            self.path,
            agent_name,
            step,
            status,
            event.latency_ms,
            event.tokens_in,
            event.tokens_out,
            model_used or "deterministic",
        )
        return event

    async def flush_to_langfuse(self) -> bool:
        """Best-effort async ingestion of masked trace events to Langfuse Cloud Free.

        Returns True if accepted by Langfuse, False if disabled or unavailable.
        Uses Langfuse's HTTP batch ingestion API so we do not pull heavy SDK trees.
        """
        settings = get_settings()
        if not settings.has_langfuse or not self.events:
            return False

        trace_id = f"cv-{self.session_id}"
        now = utc_now_iso()
        batch: list[dict[str, Any]] = [
            {
                "id": str(uuid.uuid4()),
                "type": "trace-create",
                "timestamp": now,
                "body": {
                    "id": trace_id,
                    "name": f"cv_builder:{self.path}",
                    "sessionId": self.session_id,
                    "metadata": {"path": self.path, "env": settings.app_env},
                    "tags": [self.path, settings.app_env],
                },
            }
        ]

        for ev in self.events:
            batch.append(
                {
                    "id": str(uuid.uuid4()),
                    "type": "generation-create" if ev.model_used else "span-create",
                    "timestamp": ev.timestamp,
                    "body": {
                        "id": str(uuid.uuid4()),
                        "traceId": trace_id,
                        "name": f"{ev.agent_name}.{ev.step}",
                        "model": ev.model_used or None,
                        "output": {"decision": ev.decision, "status": ev.status},
                        "metadata": _mask_obj(ev.details),
                        "usage": (
                            {"input": ev.tokens_in, "output": ev.tokens_out}
                            if ev.model_used
                            else None
                        ),
                    },
                }
            )

        raw_auth = f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}".encode("utf-8")
        auth_header = "Basic " + base64.b64encode(raw_auth).decode("ascii")
        url = settings.langfuse_host.rstrip("/") + "/api/public/ingestion"

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": auth_header, "Content-Type": "application/json"},
                    json={"batch": batch},
                )
            if resp.status_code in {200, 201, 207}:
                return True
            logger.warning("langfuse_ingestion_failed status=%d", resp.status_code)
            return False
        except Exception as exc:
            logger.warning("langfuse_ingestion_error err=%s", type(exc).__name__)
            return False
