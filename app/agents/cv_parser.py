"""Agent 2: CVParserAgent (Path B only; runs in parallel with JobAnalyzerAgent).

Converts raw extracted CV text into a source-tagged `CandidateProfile`, preserving
exact employers, titles, dates, degrees, certifications, and numbers, then runs a
deterministic number cross-check against the source CV text.
"""

from __future__ import annotations

import re

from app.guardrails import wrap_untrusted_text
from app.prompts.loader import load_prompt
from app.schemas import CandidateProfile
from app.services.llm_client import LLMClient
from app.services.telemetry import TelemetryRecorder


_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?")


def _cross_check_parser_numbers(raw_cv: str, profile: CandidateProfile) -> list[str]:
    """Flag any number emitted by the parser that does not exist verbatim in the raw CV."""
    raw_digits = {m.replace(",", "") for m in _NUMBER_TOKEN_RE.findall(raw_cv)}
    warnings: list[str] = []
    for fact_id, fact in profile.all_fact_map().items():
        if fact_id.endswith("_meta"):
            continue
        for token in _NUMBER_TOKEN_RE.findall(fact.text):
            norm = token.replace(",", "")
            if norm not in raw_digits and norm.rstrip("%") not in raw_digits:
                warnings.append(
                    f"Parser warning: number '{token}' in {fact_id} was not found verbatim in source CV."
                )
    return warnings


class CVParserAgent:
    """Parses uploaded CV text into a structured, source-tagged `CandidateProfile`."""

    name = "CVParserAgent"
    prompt_version = "v1"

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client
        self.system_prompt = load_prompt("cv_parser", self.prompt_version)

    async def run(
        self,
        cv_text: str,
        section_hints: list[str] | None = None,
        telemetry: TelemetryRecorder | None = None,
    ) -> CandidateProfile:
        """Parse CV text into `CandidateProfile` and verify numeric fidelity."""
        hints_str = ", ".join(section_hints or []) or "none detected"
        user_prompt = (
            f"Detected section hints: {hints_str}\n"
            "Parse the CV below into a structured CandidateProfile JSON. "
            "Preserve employers, job titles, dates, degrees, certifications, and numbers verbatim.\n\n"
            + wrap_untrusted_text("cv", cv_text)
        )
        profile, meta = await self.llm.generate_structured(
            role="fast",
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            schema_cls=CandidateProfile,
            temperature=0.0,
        )

        # Ensure every fact carries a non-empty unique fact_id for downstream traceability.
        seen_ids: set[str] = set()
        for idx, group in enumerate(
            (profile.summary_facts, profile.skills, profile.languages, profile.extra_facts),
            start=1,
        ):
            for f in group:
                if not f.fact_id or f.fact_id in seen_ids:
                    f.fact_id = f"cv_g{idx}_{len(seen_ids) + 1}"
                seen_ids.add(f.fact_id)

        num_warnings = _cross_check_parser_numbers(cv_text, profile)
        if num_warnings:
            profile.parser_warnings.extend(num_warnings)

        total_facts = len(profile.all_fact_map())
        if telemetry:
            telemetry.record(
                self.name,
                "parse_cv",
                (
                    f"Extracted {len(profile.experiences)} roles, {len(profile.education)} degrees, "
                    f"{len(profile.skills)} skill entries ({total_facts} traceable facts)."
                ),
                status="warning" if num_warnings else "ok",
                latency_ms=meta.latency_ms,
                tokens_in=meta.tokens_in,
                tokens_out=meta.tokens_out,
                model_used=f"{meta.provider}:{meta.model}",
                details={"experiences": len(profile.experiences), "parser_warnings": len(num_warnings)},
            )
        return profile
