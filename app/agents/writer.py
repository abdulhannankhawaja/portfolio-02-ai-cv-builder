"""Agent 5: WriterAgent (Path A & Path B).

Drafts a tailored, ATS-friendly `CVDraft` using ONLY facts from `CandidateProfile`,
attaching `source_fact_ids` to every bullet, skill, and summary statement. On Path B,
immutable identity fields (employers, titles, dates, degrees, certifications) are
re-locked programmatically from the original `CandidateProfile` so they can never drift.
"""

from __future__ import annotations

import json

from app.guardrails import wrap_untrusted_text
from app.prompts.loader import load_prompt
from app.schemas import (
    CVDraft,
    CandidateProfile,
    ClaimVerdict,
    JobProfile,
    SessionPath,
)
from app.services.llm_client import LLMClient
from app.services.telemetry import TelemetryRecorder


def _enforce_immutable_fields(draft: CVDraft, profile: CandidateProfile) -> CVDraft:
    """Programmatically restore exact original employers, titles, dates, degrees, and certs."""
    exp_map = {e.entry_id: e for e in profile.experiences}
    for d_exp in draft.experiences:
        orig = exp_map.get(d_exp.entry_id)
        if orig:
            d_exp.employer = orig.employer
            d_exp.title = orig.title
            d_exp.start_date = orig.start_date
            d_exp.end_date = orig.end_date
            if orig.location:
                d_exp.location = orig.location

    edu_map = {e.entry_id: e for e in profile.education}
    for d_edu in draft.education:
        orig = edu_map.get(d_edu.entry_id)
        if orig:
            d_edu.institution = orig.institution
            d_edu.degree = orig.degree
            d_edu.start_date = orig.start_date
            d_edu.end_date = orig.end_date
            if orig.field_of_study:
                d_edu.field_of_study = orig.field_of_study

    cert_map = {c.entry_id: c for c in profile.certifications}
    for d_cert in draft.certifications:
        orig = cert_map.get(d_cert.entry_id)
        if orig:
            d_cert.name = orig.name
            d_cert.issuer = orig.issuer
            d_cert.date = orig.date

    return draft


class WriterAgent:
    """Drafts and tailors the CV from verified `CandidateProfile` facts only."""

    name = "WriterAgent"
    prompt_version = "v1"

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client
        self.system_prompt = load_prompt("writer", self.prompt_version)

    async def run(
        self,
        *,
        path: SessionPath,
        job_profile: JobProfile,
        candidate_profile: CandidateProfile,
        attempt: int = 1,
        rejected_feedback: list[ClaimVerdict] | None = None,
        weak_match: bool = False,
        telemetry: TelemetryRecorder | None = None,
    ) -> CVDraft:
        """Generate (or revise) a `CVDraft` with full fact-level citations."""
        fact_map = candidate_profile.all_fact_map()
        compact_profile = candidate_profile.model_dump()
        compact_facts = [
            {"fact_id": fid, "category": f.category, "text": f.text, "source": f.source_label}
            for fid, f in fact_map.items()
        ]

        feedback_block = ""
        if rejected_feedback:
            items = [
                {
                    "claim_id": v.claim_id,
                    "section": v.section,
                    "claim_text": v.claim_text,
                    "reason": v.reason,
                }
                for v in rejected_feedback
            ]
            feedback_block = (
                "\n\n[FACT-CHECKER REJECTED CLAIMS — FIX OR REMOVE EVERY ONE]:\n"
                + json.dumps(items, ensure_ascii=False)
            )

        user_prompt = (
            f"MODE: {'Path A (build from scratch)' if path == SessionPath.BUILD_FROM_SCRATCH else 'Path B (optimize existing CV — include change_log)'}\n"
            f"Attempt: {attempt}\n"
            f"allow_protected_attributes: {candidate_profile.allow_protected_attributes}\n"
            f"weak_match: {weak_match}\n"
            f"Valid fact_ids you may cite: {json.dumps(list(fact_map.keys()))}\n\n"
            + wrap_untrusted_text("jd", json.dumps(job_profile.model_dump(), ensure_ascii=False))
            + "\n\n"
            + wrap_untrusted_text(
                "profile",
                json.dumps(
                    {
                        "profile": compact_profile,
                        "fact_index": compact_facts,
                    },
                    ensure_ascii=False,
                ),
            )
            + feedback_block
        )

        draft, meta = await self.llm.generate_structured(
            role="writer",
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            schema_cls=CVDraft,
            temperature=0.15,
        )

        # Keep contact metadata grounded in CandidateProfile (never hallucinated email/phone).
        if candidate_profile.full_name:
            draft.full_name = candidate_profile.full_name
        draft.email = candidate_profile.email
        draft.phone = candidate_profile.phone
        draft.location = candidate_profile.location
        draft.links = list(candidate_profile.links)

        # Enforce immutable employers, titles, dates, degrees, and certifications on Path B.
        if path == SessionPath.OPTIMIZE_EXISTING:
            draft = _enforce_immutable_fields(draft, candidate_profile)

        bullet_count = (
            sum(len(e.bullets) for e in draft.experiences)
            + sum(len(p.bullets) for p in draft.projects)
            + sum(len(ed.details) for ed in draft.education)
        )
        if telemetry:
            telemetry.record(
                self.name,
                f"write_attempt_{attempt}",
                (
                    f"Drafted {len(draft.experiences)} roles, {bullet_count} bullets, "
                    f"{len(draft.skills)} skills, {len(draft.change_log)} change-log entries."
                ),
                status="ok",
                latency_ms=meta.latency_ms,
                tokens_in=meta.tokens_in,
                tokens_out=meta.tokens_out,
                model_used=f"{meta.provider}:{meta.model}",
                details={"attempt": attempt, "bullets": bullet_count, "change_log": len(draft.change_log)},
            )
        return draft
