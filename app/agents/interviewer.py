"""Agent 4: InterviewerAgent (Path A full interview & Path B gap interview).

Conducts a targeted, recruiter-grade multi-turn interview with strict question
limits, extracts structured facts with provenance (`Interview Q{n}`), flags
contradictions against existing CV facts, handles refusals/"I don't have it",
and politely redirects off-topic replies without inventing anything.
"""

from __future__ import annotations

import json

from app.config import get_settings
from app.guardrails import wrap_untrusted_text
from app.prompts.loader import load_prompt
from app.schemas import (
    CandidateProfile,
    FactSourceType,
    GapAnalysis,
    InterviewMessage,
    InterviewerTurnResult,
    JobProfile,
    SessionPath,
)
from app.services.llm_client import LLMClient
from app.services.telemetry import TelemetryRecorder


class InterviewerAgent:
    """Asks job-specific questions and extracts source-tagged facts turn by turn."""

    name = "InterviewerAgent"
    prompt_version = "v1"

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client
        self.system_prompt = load_prompt("interviewer", self.prompt_version)

    async def run_turn(
        self,
        *,
        path: SessionPath,
        job_profile: JobProfile,
        candidate_profile: CandidateProfile,
        messages: list[InterviewMessage],
        question_count: int,
        latest_user_answer: str | None = None,
        gap_analysis: GapAnalysis | None = None,
        telemetry: TelemetryRecorder | None = None,
    ) -> InterviewerTurnResult:
        """Execute one interviewer turn (either initial question or answer + next Q)."""
        settings = get_settings()
        max_q = (
            settings.max_interview_questions
            if path == SessionPath.BUILD_FROM_SCRATCH
            else settings.max_gap_questions
        )
        next_q_num = question_count + 1

        # Hard stop guard: never exceed loop limit even if called once past max_q.
        if question_count >= max_q and latest_user_answer is None:
            return InterviewerTurnResult(
                done=True,
                next_question=None,
                assistant_message="We have reached the maximum number of interview questions. Please review your profile before generating your CV.",
                stop_reason="max_questions_reached",
            )

        compact_facts = [
            {"fact_id": fid, "category": f.category, "text": f.text, "source": f.source_label}
            for fid, f in candidate_profile.all_fact_map().items()
        ]
        recent_history = [
            {"role": m.role, "content": m.content}
            for m in messages[-8:]
        ]
        gap_block = (
            json.dumps(
                {
                    "plausible_gaps": gap_analysis.plausible_gaps,
                    "items": [
                        i.model_dump() for i in gap_analysis.items if i.plausible_to_ask
                    ],
                },
                ensure_ascii=False,
            )
            if gap_analysis
            else "N/A (Path A full interview)"
        )

        mode_instructions = (
            f"MODE: {'Path A (build from scratch)' if path == SessionPath.BUILD_FROM_SCRATCH else 'Path B (plausible gaps only)'}\n"
            f"Questions already asked: {question_count} / {max_q}\n"
            f"Next question number (if asking): {next_q_num}\n"
            f"If question_count + 1 >= {max_q} after extracting facts from this answer, set done=true and stop_reason='max_questions_reached'.\n"
        )
        user_answer_block = (
            wrap_untrusted_text("answer", latest_user_answer)
            if latest_user_answer is not None
            else "(No user answer yet — ask the very first targeted question.)"
        )

        user_prompt = (
            f"{mode_instructions}\n"
            f"Plausible gaps (Path B): {gap_block}\n\n"
            f"Recent transcript: {json.dumps(recent_history, ensure_ascii=False)}\n\n"
            + wrap_untrusted_text("jd", json.dumps(job_profile.model_dump(), ensure_ascii=False))
            + "\n\n"
            + wrap_untrusted_text("cv_profile", json.dumps(compact_facts, ensure_ascii=False))
            + "\n\n"
            + f"Latest user answer:\n{user_answer_block}"
        )

        result, meta = await self.llm.generate_structured(
            role="fast",
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            schema_cls=InterviewerTurnResult,
            temperature=0.2,
        )

        # Deterministic provenance enforcement on newly extracted interview facts.
        q_label_num = max(1, question_count) if latest_user_answer is not None else next_q_num
        for idx, fact in enumerate(result.extracted_facts, start=1):
            fact.source_type = FactSourceType.INTERVIEW
            fact.source_label = f"Interview Q{q_label_num}"
            if not fact.fact_id or not fact.fact_id.startswith("int_"):
                fact.fact_id = f"int_q{q_label_num}_{idx}"

        # Deterministic loop-limit enforcement (never trust LLM alone to stop!).
        if latest_user_answer is not None and question_count >= max_q:
            result.done = True
            result.next_question = None
            result.stop_reason = result.stop_reason or "max_questions_reached"
            if not result.assistant_message:
                result.assistant_message = (
                    "Thank you! We reached the interview question limit. "
                    "Please review and edit your collected profile before generating your CV."
                )

        if result.done:
            result.next_question = None
            result.stop_reason = result.stop_reason or "profile_sufficient"

        if telemetry:
            decision = (
                f"Stopped ({result.stop_reason}); extracted {len(result.extracted_facts)} facts."
                if result.done
                else (
                    f"Redirected off-topic input."
                    if result.off_topic
                    else f"Extracted {len(result.extracted_facts)} facts, {len(result.contradictions)} contradictions; asked Q{next_q_num}."
                )
            )
            telemetry.record(
                self.name,
                f"turn_{question_count}",
                decision,
                status="warning" if (result.off_topic or result.contradictions) else "ok",
                latency_ms=meta.latency_ms,
                tokens_in=meta.tokens_in,
                tokens_out=meta.tokens_out,
                model_used=f"{meta.provider}:{meta.model}",
                details={
                    "extracted": len(result.extracted_facts),
                    "contradictions": len(result.contradictions),
                    "done": result.done,
                    "follow_up": result.follow_up_needed,
                },
            )
        return result
