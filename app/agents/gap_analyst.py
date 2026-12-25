"""Agent 3: GapAnalystAgent (Path B only).

Compares `JobProfile` against `CandidateProfile` to classify requirements as
`matched`, `transferable`, or `missing`, identify only *plausible* missing
must-have questions, and flag weak matches honestly without overstating fit.
"""

from __future__ import annotations

import json

from app.guardrails import wrap_untrusted_text
from app.prompts.loader import load_prompt
from app.schemas import (
    CandidateProfile,
    GapAnalysis,
    GapStatus,
    JobProfile,
    RequirementPriority,
)
from app.services.llm_client import LLMClient
from app.services.telemetry import TelemetryRecorder


class GapAnalystAgent:
    """Produces an honest requirement-by-requirement gap analysis for Path B."""

    name = "GapAnalystAgent"
    prompt_version = "v1"

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client
        self.system_prompt = load_prompt("gap_analyst", self.prompt_version)

    async def run(
        self,
        job_profile: JobProfile,
        candidate_profile: CandidateProfile,
        telemetry: TelemetryRecorder | None = None,
    ) -> GapAnalysis:
        """Compare job requirements with parsed CV facts and validate citations."""
        fact_map = candidate_profile.all_fact_map()
        compact_facts = [
            {"fact_id": fid, "category": f.category, "text": f.text, "source": f.source_label}
            for fid, f in fact_map.items()
        ]
        user_prompt = (
            "Compare the target JobProfile against the candidate's verified facts.\n\n"
            + wrap_untrusted_text("jd", json.dumps(job_profile.model_dump(), ensure_ascii=False))
            + "\n\n"
            + wrap_untrusted_text("cv_profile", json.dumps(compact_facts, ensure_ascii=False))
        )
        analysis, meta = await self.llm.generate_structured(
            role="fast",
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            schema_cls=GapAnalysis,
            temperature=0.0,
        )

        # Deterministic hygiene: strip any hallucinated evidence_fact_ids and recompute counts.
        matched = 0
        transferable = 0
        missing = 0
        must_total = 0
        must_covered = 0
        plausible: list[str] = []

        for item in analysis.items:
            item.evidence_fact_ids = [fid for fid in item.evidence_fact_ids if fid in fact_map]
            # Downgrade matched/transferable claims with zero valid evidence to missing.
            if item.status in {GapStatus.MATCHED, GapStatus.TRANSFERABLE} and not item.evidence_fact_ids:
                item.status = GapStatus.MISSING
                item.evidence_note = "No valid source fact found in CV."
            if item.status == GapStatus.MATCHED:
                matched += 1
            elif item.status == GapStatus.TRANSFERABLE:
                transferable += 1
            else:
                missing += 1
                if item.priority == RequirementPriority.MUST_HAVE and item.plausible_to_ask:
                    plausible.append(item.requirement)
            if item.priority == RequirementPriority.MUST_HAVE:
                must_total += 1
                if item.status in {GapStatus.MATCHED, GapStatus.TRANSFERABLE}:
                    must_covered += 1

        analysis.matched_count = matched
        analysis.transferable_count = transferable
        analysis.missing_count = missing
        analysis.plausible_gaps = plausible

        # Deterministic honesty override: if <40% of must-haves are covered, mark weak_match.
        if must_total > 0 and (must_covered / must_total) < 0.4:
            analysis.weak_match = True
            if not analysis.fit_summary:
                analysis.fit_summary = (
                    f"Honest assessment: weak match ({must_covered}/{must_total} must-have requirements covered). "
                    "Only verified facts and transferable skills will be included."
                )

        if telemetry:
            telemetry.record(
                self.name,
                "gap_analysis",
                (
                    f"Matched {matched}, transferable {transferable}, missing {missing} "
                    f"({len(plausible)} plausible gaps). weak_match={analysis.weak_match}."
                ),
                status="warning" if analysis.weak_match else "ok",
                latency_ms=meta.latency_ms,
                tokens_in=meta.tokens_in,
                tokens_out=meta.tokens_out,
                model_used=f"{meta.provider}:{meta.model}",
                details={"matched": matched, "transferable": transferable, "missing": missing, "weak_match": analysis.weak_match},
            )
        return analysis
