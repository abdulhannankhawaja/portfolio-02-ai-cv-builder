"""Agent 1: JobAnalyzerAgent.

Validates that the input is a genuine job description and extracts a structured
`JobProfile` (role, seniority, must-have/nice-to-have skills, responsibilities,
ATS keywords, clarity score).
"""

from __future__ import annotations

from app.guardrails import GuardrailError, wrap_untrusted_text
from app.prompts.loader import load_prompt
from app.schemas import JobProfile
from app.services.llm_client import LLMClient
from app.services.telemetry import TelemetryRecorder


def _dedupe_clean(items: list[str], limit: int = 30) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        clean = item.strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            out.append(clean)
        if len(out) >= limit:
            break
    return out


class JobAnalyzerAgent:
    """Extracts structured requirements and ATS keywords from a job description."""

    name = "JobAnalyzerAgent"
    prompt_version = "v1"

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client
        self.system_prompt = load_prompt("job_analyzer", self.prompt_version)

    async def run(
        self,
        jd_text: str,
        telemetry: TelemetryRecorder | None = None,
    ) -> JobProfile:
        """Analyze JD text and return a validated `JobProfile`.

        Raises `GuardrailError(400)` if the LLM semantically confirms the input
        is not a real job description.
        """
        user_prompt = (
            "Analyze the job description below and return the structured JobProfile JSON.\n\n"
            + wrap_untrusted_text("jd", jd_text)
        )
        profile, meta = await self.llm.generate_structured(
            role="fast",
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            schema_cls=JobProfile,
            temperature=0.0,
        )

        # Normalize & deduplicate extracted keyword lists deterministically.
        profile.must_have_skills = _dedupe_clean(profile.must_have_skills, 25)
        profile.nice_to_have_skills = _dedupe_clean(profile.nice_to_have_skills, 20)
        profile.responsibilities = _dedupe_clean(profile.responsibilities, 12)
        profile.ats_keywords = _dedupe_clean(
            [*profile.ats_keywords, *profile.must_have_skills, *profile.nice_to_have_skills],
            40,
        )

        if not profile.is_valid_jd:
            reason = profile.rejection_reason or "Input does not appear to be a valid job description."
            if telemetry:
                telemetry.record(
                    self.name,
                    "analyze_jd",
                    f"Rejected non-JD: {reason}",
                    status="rejected",
                    latency_ms=meta.latency_ms,
                    tokens_in=meta.tokens_in,
                    tokens_out=meta.tokens_out,
                    model_used=f"{meta.provider}:{meta.model}",
                )
            raise GuardrailError(
                error_code="INVALID_JD",
                message=reason,
                http_status=400,
                rule="llm_jd_validation",
            )

        if telemetry:
            telemetry.record(
                self.name,
                "analyze_jd",
                (
                    f"Parsed '{profile.role_title or 'Role'}' ({profile.seniority}) — "
                    f"{len(profile.must_have_skills)} must-haves, {len(profile.ats_keywords)} ATS keywords."
                ),
                status="warning" if profile.jd_warnings else "ok",
                latency_ms=meta.latency_ms,
                tokens_in=meta.tokens_in,
                tokens_out=meta.tokens_out,
                model_used=f"{meta.provider}:{meta.model}",
                details={"clarity_score": profile.clarity_score, "must_have_count": len(profile.must_have_skills)},
            )
        return profile
