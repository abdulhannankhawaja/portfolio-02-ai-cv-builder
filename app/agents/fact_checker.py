"""Agent 6: FactCheckerAgent — independent verifier enforcing the Golden Rule.

Combines two defense layers:
  1. **Deterministic Verification (unbypassable):**
     - Every bullet, skill, and summary statement cites ≥1 valid `fact_id`.
     - Every number, percentage, currency, or year in a claim exists in its cited
       source fact(s) (handles commas and `10k` ≈ `10000` normalization).
     - On Path B, original employers, job titles, dates, degrees, and
       certifications match `CandidateProfile.immutable_snapshot()`.
  2. **Independent Cross-Model LLM Entailment (`role="verifier"` -> Groq first):**
     - Catches semantic inflation ("assisted" -> "led"), unstated tools, and
       exaggerated seniority using a different model family than WriterAgent.

Also provides `strip_unsupported_claims()` so that once the retry limit is
reached, zero unsupported claims can ever leak into the final PDF/DOCX CV.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from app.guardrails import wrap_untrusted_text
from app.prompts.loader import load_prompt
from app.schemas import (
    CVDraft,
    CandidateProfile,
    ClaimVerdict,
    FactCheckReport,
    SessionPath,
    VerificationVerdict,
)
from app.services.llm_client import LLMClient
from app.services.telemetry import TelemetryRecorder


_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])\$?\d+(?:[.,]\d+)?(?:%|(?:k|m|b)\b)?", re.I)


def _normalize_number_token(token: str) -> str:
    """Normalize numeric tokens like `10,000`, `$50k`, `30%` for fair comparison."""
    clean = token.lower().replace(",", "").replace("$", "").strip()
    if clean.endswith("%"):
        return clean
    mult = 1
    if clean.endswith("k"):
        mult, clean = 1000, clean[:-1]
    elif clean.endswith("m"):
        mult, clean = 1_000_000, clean[:-1]
    elif clean.endswith("b"):
        mult, clean = 1_000_000_000, clean[:-1]
    try:
        num = float(clean) * mult
        return str(int(num)) if num.is_integer() else str(num)
    except ValueError:
        return clean


def _extract_claim_numbers(text: str) -> list[str]:
    return [_normalize_number_token(t) for t in _NUMBER_RE.findall(text)]


def _collect_draft_claims(draft: CVDraft) -> list[dict[str, Any]]:
    """Flatten every verifiable statement in `CVDraft` into audit items."""
    claims: list[dict[str, Any]] = []
    if draft.summary.strip():
        claims.append(
            {
                "claim_id": "summary",
                "section": "summary",
                "claim_text": draft.summary.strip(),
                "cited_fact_ids": list(draft.summary_source_fact_ids),
            }
        )
    for exp in draft.experiences:
        for b in exp.bullets:
            claims.append(
                {
                    "claim_id": b.bullet_id,
                    "section": f"experience:{exp.employer}",
                    "claim_text": b.text,
                    "cited_fact_ids": list(b.source_fact_ids),
                }
            )
    for proj in draft.projects:
        for b in proj.bullets:
            claims.append(
                {
                    "claim_id": b.bullet_id,
                    "section": f"project:{proj.name}",
                    "claim_text": b.text,
                    "cited_fact_ids": list(b.source_fact_ids),
                }
            )
    for edu in draft.education:
        for d in edu.details:
            claims.append(
                {
                    "claim_id": d.bullet_id,
                    "section": f"education:{edu.institution}",
                    "claim_text": d.text,
                    "cited_fact_ids": list(d.source_fact_ids),
                }
            )
    for idx, skill in enumerate(draft.skills, start=1):
        claims.append(
            {
                "claim_id": f"skill_{idx}",
                "section": "skills",
                "claim_text": skill.name,
                "cited_fact_ids": list(skill.source_fact_ids),
            }
        )
    return claims


def _check_immutable_fields(
    draft: CVDraft,
    profile: CandidateProfile,
) -> list[ClaimVerdict]:
    """Ensure Path B employers, titles, dates, degrees, and certs were never altered."""
    snap = profile.immutable_snapshot()
    failures: list[ClaimVerdict] = []

    def _norm(s: str) -> str:
        return " ".join((s or "").lower().split())

    for d_exp in draft.experiences:
        orig = snap.get(d_exp.entry_id)
        if not orig or orig.get("kind") != "experience":
            continue
        for field_name in ("employer", "title", "start_date", "end_date"):
            if _norm(getattr(d_exp, field_name)) != _norm(orig[field_name]):
                failures.append(
                    ClaimVerdict(
                        claim_id=f"immutable_{d_exp.entry_id}_{field_name}",
                        section=f"experience:{orig['employer']}",
                        claim_text=f"{field_name}='{getattr(d_exp, field_name)}'",
                        cited_fact_ids=[f"{d_exp.entry_id}_meta"],
                        verdict=VerificationVerdict.REJECTED,
                        reason=f"Immutable field '{field_name}' changed from '{orig[field_name]}' to '{getattr(d_exp, field_name)}'.",
                        check_source="deterministic",
                    )
                )

    for d_edu in draft.education:
        orig = snap.get(d_edu.entry_id)
        if not orig or orig.get("kind") != "education":
            continue
        for field_name in ("institution", "degree", "start_date", "end_date"):
            if _norm(getattr(d_edu, field_name)) != _norm(orig[field_name]):
                failures.append(
                    ClaimVerdict(
                        claim_id=f"immutable_{d_edu.entry_id}_{field_name}",
                        section=f"education:{orig['institution']}",
                        claim_text=f"{field_name}='{getattr(d_edu, field_name)}'",
                        cited_fact_ids=[f"{d_edu.entry_id}_meta"],
                        verdict=VerificationVerdict.REJECTED,
                        reason=f"Immutable field '{field_name}' changed from '{orig[field_name]}' to '{getattr(d_edu, field_name)}'.",
                        check_source="deterministic",
                    )
                )

    for d_cert in draft.certifications:
        orig = snap.get(d_cert.entry_id)
        if not orig or orig.get("kind") != "certification":
            continue
        for field_name in ("name", "issuer", "date"):
            if _norm(getattr(d_cert, field_name)) != _norm(orig[field_name]):
                failures.append(
                    ClaimVerdict(
                        claim_id=f"immutable_{d_cert.entry_id}_{field_name}",
                        section=f"certification:{orig['name']}",
                        claim_text=f"{field_name}='{getattr(d_cert, field_name)}'",
                        cited_fact_ids=[f"{d_cert.entry_id}_meta"],
                        verdict=VerificationVerdict.REJECTED,
                        reason=f"Immutable field '{field_name}' changed from '{orig[field_name]}' to '{getattr(d_cert, field_name)}'.",
                        check_source="deterministic",
                    )
                )
    return failures


class _LLMFactVerdictBatch(BaseModel):
    """Internal schema returned by the independent LLM verifier."""

    verdicts: list[ClaimVerdict] = Field(default_factory=list)


class FactCheckerAgent:
    """Independently audits every claim in a `CVDraft` against `CandidateProfile`."""

    name = "FactCheckerAgent"
    prompt_version = "v1"

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client
        self.system_prompt = load_prompt("fact_checker", self.prompt_version)

    async def run(
        self,
        *,
        path: SessionPath,
        draft: CVDraft,
        candidate_profile: CandidateProfile,
        attempt: int = 1,
        telemetry: TelemetryRecorder | None = None,
    ) -> FactCheckReport:
        """Audit every claim using deterministic checks followed by LLM entailment."""
        fact_map = candidate_profile.all_fact_map()
        claims = _collect_draft_claims(draft)

        verdicts: list[ClaimVerdict] = []
        numeric_failures: list[str] = []
        claims_for_llm: list[dict[str, Any]] = []

        # Layer A1: Path B immutable identity fields check
        immutable_failures = (
            _check_immutable_fields(draft, candidate_profile)
            if path == SessionPath.OPTIMIZE_EXISTING
            else []
        )
        verdicts.extend(immutable_failures)

        # Layer A2: Source fact existence & strict numeric provenance check
        for claim in claims:
            cited = claim["cited_fact_ids"]
            valid_cited = [fid for fid in cited if fid in fact_map]
            if not valid_cited:
                verdicts.append(
                    ClaimVerdict(
                        claim_id=claim["claim_id"],
                        section=claim["section"],
                        claim_text=claim["claim_text"],
                        cited_fact_ids=cited,
                        verdict=VerificationVerdict.REJECTED,
                        reason="Claim does not cite any valid source_fact_id from CandidateProfile.",
                        check_source="deterministic",
                    )
                )
                continue

            # Gather all numbers across the cited source facts (normalized).
            source_text_joined = " ".join(fact_map[fid].text for fid in valid_cited)
            allowed_numbers = set(_extract_claim_numbers(source_text_joined))
            claim_numbers = _extract_claim_numbers(claim["claim_text"])
            unsupported_nums = [n for n in claim_numbers if n not in allowed_numbers]
            if unsupported_nums:
                msg = (
                    f"Unsupported number(s) {', '.join(unsupported_nums)} not found in cited facts "
                    f"({', '.join(valid_cited)})."
                )
                numeric_failures.append(f"{claim['claim_id']}: {msg}")
                verdicts.append(
                    ClaimVerdict(
                        claim_id=claim["claim_id"],
                        section=claim["section"],
                        claim_text=claim["claim_text"],
                        cited_fact_ids=valid_cited,
                        verdict=VerificationVerdict.REJECTED,
                        reason=msg,
                        check_source="deterministic",
                    )
                )
                continue

            claims_for_llm.append(
                {
                    "claim_id": claim["claim_id"],
                    "section": claim["section"],
                    "claim_text": claim["claim_text"],
                    "cited_fact_ids": valid_cited,
                    "source_facts": [
                        {"fact_id": fid, "text": fact_map[fid].text} for fid in valid_cited
                    ],
                }
            )

        # Layer B: Independent cross-model LLM entailment check
        latency_ms = tokens_in = tokens_out = 0
        model_used = "deterministic"
        if claims_for_llm:
            user_prompt = (
                "Audit each claim strictly against its cited source_facts. "
                "Return one ClaimVerdict per claim with check_source='llm_verifier'.\n\n"
                + wrap_untrusted_text("draft", json.dumps(claims_for_llm, ensure_ascii=False))
            )
            batch, meta = await self.llm.generate_structured(
                role="verifier",
                system_prompt=self.system_prompt,
                user_prompt=user_prompt,
                schema_cls=_LLMFactVerdictBatch,
                temperature=0.0,
            )
            latency_ms = meta.latency_ms
            tokens_in = meta.tokens_in
            tokens_out = meta.tokens_out
            model_used = f"{meta.provider}:{meta.model}"

            returned_by_id = {v.claim_id: v for v in batch.verdicts}
            for claim in claims_for_llm:
                cid = claim["claim_id"]
                llm_v = returned_by_id.get(cid)
                if llm_v is None:
                    # Conservative fail-safe: missing verifier verdict is NOT silently passed.
                    verdicts.append(
                        ClaimVerdict(
                            claim_id=cid,
                            section=claim["section"],
                            claim_text=claim["claim_text"],
                            cited_fact_ids=claim["cited_fact_ids"],
                            verdict=VerificationVerdict.REJECTED,
                            reason="Verifier omitted this claim; flagged for safety.",
                            check_source="llm_verifier",
                        )
                    )
                else:
                    llm_v.check_source = "llm_verifier"
                    llm_v.cited_fact_ids = claim["cited_fact_ids"]
                    verdicts.append(llm_v)

        supported_count = sum(1 for v in verdicts if v.verdict == VerificationVerdict.SUPPORTED)
        rejected_count = sum(1 for v in verdicts if v.verdict == VerificationVerdict.REJECTED)
        report = FactCheckReport(
            attempt=attempt,
            overall_passed=(rejected_count == 0),
            supported_count=supported_count,
            rejected_count=rejected_count,
            removed_count=0,
            immutable_fields_intact=(not immutable_failures),
            numeric_check_failures=numeric_failures,
            verdicts=verdicts,
        )

        if telemetry:
            telemetry.record(
                self.name,
                f"verify_attempt_{attempt}",
                (
                    f"Attempt {attempt}: {supported_count} supported, {rejected_count} rejected "
                    f"(immutable_intact={report.immutable_fields_intact})."
                ),
                status="ok" if report.overall_passed else "rejected",
                latency_ms=latency_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                model_used=model_used,
                details={
                    "attempt": attempt,
                    "supported": supported_count,
                    "rejected": rejected_count,
                    "numeric_failures": len(numeric_failures),
                    "immutable_intact": report.immutable_fields_intact,
                },
            )
        return report


def strip_unsupported_claims(
    draft: CVDraft,
    report: FactCheckReport,
) -> tuple[CVDraft, FactCheckReport]:
    """Deterministically strip every still-rejected claim after retry limit is hit."""
    rejected_ids = {v.claim_id for v in report.verdicts if v.verdict == VerificationVerdict.REJECTED}
    if not rejected_ids:
        return draft, report

    if "summary" in rejected_ids:
        draft.summary = ""
        draft.summary_source_fact_ids = []

    for exp in draft.experiences:
        exp.bullets = [b for b in exp.bullets if b.bullet_id not in rejected_ids]
    for proj in draft.projects:
        proj.bullets = [b for b in proj.bullets if b.bullet_id not in rejected_ids]
    for edu in draft.education:
        edu.details = [d for d in edu.details if d.bullet_id not in rejected_ids]

    kept_skills = []
    for idx, skill in enumerate(draft.skills, start=1):
        if f"skill_{idx}" not in rejected_ids:
            kept_skills.append(skill)
    draft.skills = kept_skills

    removed_count = 0
    for v in report.verdicts:
        if v.verdict == VerificationVerdict.REJECTED:
            v.verdict = VerificationVerdict.REMOVED
            v.check_source = "strip_final"
            removed_count += 1

    report.removed_count = removed_count
    report.rejected_count = 0
    report.overall_passed = True
    return draft, report
