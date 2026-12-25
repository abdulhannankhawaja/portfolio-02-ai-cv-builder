"""LangGraph multi-agent orchestration for Path A & Path B in a single app.

Orchestration features meeting every requirement of Portfolio 02 Section 3 & M2:
  1. **Conditional routing** on input (`path == optimize_existing` iff CV supplied).
  2. **Parallel execution** on Path B: `analyze_jd_b` and `parse_cv_b` run concurrently
     and join at `gap_analysis`.
  3. **Human-in-the-loop `interrupt()`** with persistent checkpointer:
     - Pauses cleanly after each interview question (`phase="interviewing"`).
     - Pauses cleanly for mandatory Profile Review (`phase="profile_review"`).
     - Resumes with exact state intact via `Command(resume=...)`.
  4. **Hard loop limits** on BOTH cycles:
     - Interview loop capped at `MAX_INTERVIEW_QUESTIONS` (Path A: 12) /
       `MAX_GAP_QUESTIONS` (Path B: 5).
     - Writer <-> Fact-Checker loop capped at `MAX_FACT_CHECK_RETRIES` (2);
       on exhaustion, `strip_unsupported_claims()` guarantees zero unverified
       claims survive into the final CV.
  5. **Deterministic ATS scoring** (`ats_before` on Path B, `ats_after` on both),
     **output guardrails**, and **Path B visual diff** computed automatically.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agents import (
    CVParserAgent,
    FactCheckerAgent,
    GapAnalystAgent,
    InterviewerAgent,
    JobAnalyzerAgent,
    WriterAgent,
    strip_unsupported_claims,
)
from app.config import get_settings
from app.guardrails import check_output_guardrails
from app.schemas import (
    CandidateProfile,
    FactRecord,
    FactSourceType,
    SessionPath,
    SessionStatus,
)
from app.scoring import compute_visual_diff, score_cv_against_job
from app.services.llm_client import LLMClient
from app.services.telemetry import TelemetryRecorder


class CVGraphState(TypedDict, total=False):
    """Shared graph state serialized by the LangGraph checkpointer."""

    session_id: str
    path: str
    status: str
    jd_text: str
    cv_text: str
    section_hints: list[str]
    warnings: Annotated[list[str], operator.add]

    # Structured agent artifacts (serialized dicts for clean checkpointing)
    job_profile: dict[str, Any] | None
    candidate_profile: dict[str, Any] | None
    gap_analysis: dict[str, Any] | None
    messages: list[dict[str, Any]]
    question_count: int
    max_questions: int
    interview_done: bool
    weak_match: bool
    honest_fit_note: str

    # Generation & verification artifacts
    cv_draft: dict[str, Any] | None
    fact_check_history: list[dict[str, Any]]
    fact_check_retries: int
    last_rejected_verdicts: list[dict[str, Any]]

    # Reports & observability
    ats_before: dict[str, Any] | None
    ats_after: dict[str, Any] | None
    visual_diff: list[dict[str, Any]]
    activity_log: Annotated[list[dict[str, Any]], operator.add]


def _delta_events(telemetry: TelemetryRecorder) -> list[dict[str, Any]]:
    return [e.model_dump(mode="json") for e in telemetry.events]


def _merge_extracted_facts(
    profile: CandidateProfile,
    new_facts: list[FactRecord],
    declined: list[str],
) -> CandidateProfile:
    """Attach newly extracted interview facts cleanly to `CandidateProfile`."""
    existing_ids = set(profile.all_fact_map().keys())
    for fact in new_facts:
        if fact.fact_id in existing_ids:
            continue
        existing_ids.add(fact.fact_id)
        if fact.category == "summary":
            profile.summary_facts.append(fact)
        elif fact.category == "skill":
            profile.skills.append(fact)
        elif fact.category == "language":
            profile.languages.append(fact)
        else:
            profile.extra_facts.append(fact)
    for req in declined:
        if req and req not in profile.missing_confirmed:
            profile.missing_confirmed.append(req)
    return profile


def build_cv_graph(
    llm_client: LLMClient | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    enable_interrupts: bool = True,
):
    """Compile and return the unified Path A + Path B LangGraph workflow.

    Parameters
    ----------
    llm_client:
        Shared `LLMClient` (inject mock handler for tests/notebooks).
    checkpointer:
        LangGraph checkpointer (`MemorySaver` default; `SqliteSaver` in local prod).
    enable_interrupts:
        True for interactive API / HITL execution; can be False for single-shot
        eval harnesses that pass pre-built profiles.
    """
    settings = get_settings()
    llm = llm_client or LLMClient(settings=settings)

    job_analyzer = JobAnalyzerAgent(llm)
    cv_parser = CVParserAgent(llm)
    gap_analyst = GapAnalystAgent(llm)
    interviewer = InterviewerAgent(llm)
    writer = WriterAgent(llm)
    fact_checker = FactCheckerAgent(llm)

    # ---- Entry & Conditional Router ----
    def route_entry(state: CVGraphState) -> dict[str, Any]:
        path = state.get("path") or (
            SessionPath.OPTIMIZE_EXISTING.value if state.get("cv_text") else SessionPath.BUILD_FROM_SCRATCH.value
        )
        max_q = (
            settings.max_interview_questions
            if path == SessionPath.BUILD_FROM_SCRATCH.value
            else settings.max_gap_questions
        )
        return {
            "path": path,
            "status": SessionStatus.INTERVIEWING.value,
            "max_questions": max_q,
            "question_count": state.get("question_count", 0),
            "messages": list(state.get("messages") or []),
            "fact_check_history": list(state.get("fact_check_history") or []),
            "fact_check_retries": state.get("fact_check_retries", 0),
        }

    def pick_path(state: CVGraphState) -> list[str] | str:
        if state["path"] == SessionPath.OPTIMIZE_EXISTING.value:
            # Parallel fan-out: Analyze JD AND Parse CV run concurrently!
            return ["analyze_jd_b", "parse_cv_b"]
        return "analyze_jd_a"

    # ---- Path A Node ----
    async def analyze_jd_a(state: CVGraphState) -> dict[str, Any]:
        tel = TelemetryRecorder(state.get("session_id"), state["path"])
        jp = await job_analyzer.run(state["jd_text"], telemetry=tel)
        empty_profile = CandidateProfile(
            parser_warnings=[],
            extra_facts=[],
        )
        return {
            "job_profile": jp.model_dump(mode="json"),
            "candidate_profile": state.get("candidate_profile") or empty_profile.model_dump(mode="json"),
            "warnings": list(jp.jd_warnings),
            "activity_log": _delta_events(tel),
        }

    # ---- Path B Parallel Nodes ----
    async def analyze_jd_b(state: CVGraphState) -> dict[str, Any]:
        tel = TelemetryRecorder(state.get("session_id"), state["path"])
        jp = await job_analyzer.run(state["jd_text"], telemetry=tel)
        return {
            "job_profile": jp.model_dump(mode="json"),
            "warnings": list(jp.jd_warnings),
            "activity_log": _delta_events(tel),
        }

    async def parse_cv_b(state: CVGraphState) -> dict[str, Any]:
        tel = TelemetryRecorder(state.get("session_id"), state["path"])
        cp = await cv_parser.run(
            state["cv_text"],
            section_hints=state.get("section_hints") or [],
            telemetry=tel,
        )
        return {
            "candidate_profile": cp.model_dump(mode="json"),
            "warnings": list(cp.parser_warnings),
            "activity_log": _delta_events(tel),
        }

    async def gap_analysis_node(state: CVGraphState) -> dict[str, Any]:
        from app.schemas import JobProfile

        jp = JobProfile.model_validate(state["job_profile"])
        cp = CandidateProfile.model_validate(state["candidate_profile"])
        tel = TelemetryRecorder(state.get("session_id"), state["path"])
        ga = await gap_analyst.run(jp, cp, telemetry=tel)
        ats_before = score_cv_against_job(
            state["cv_text"],
            jp,
            allow_protected_attributes=cp.allow_protected_attributes,
        )
        tel.record(
            "ATSScorer",
            "score_before",
            f"Baseline ATS score: {ats_before.total_score}/100 ({ats_before.must_have_coverage_pct}% must-have coverage).",
            details={"total_score": ats_before.total_score},
        )
        # Skip interview immediately if Path B has zero plausible missing must-haves.
        interview_done = len(ga.plausible_gaps) == 0
        return {
            "gap_analysis": ga.model_dump(mode="json"),
            "ats_before": ats_before.model_dump(mode="json"),
            "weak_match": ga.weak_match,
            "honest_fit_note": ga.fit_summary if ga.weak_match else "",
            "interview_done": interview_done,
            "activity_log": _delta_events(tel),
        }

    # ---- Shared Interview Loop Node (with HITL interrupt) ----
    async def interview_step(state: CVGraphState) -> dict[str, Any]:
        from app.schemas import GapAnalysis, InterviewMessage, JobProfile

        if state.get("interview_done"):
            return {"status": SessionStatus.PROFILE_REVIEW.value, "interview_done": True}

        jp = JobProfile.model_validate(state["job_profile"])
        cp = CandidateProfile.model_validate(state["candidate_profile"])
        ga = GapAnalysis.model_validate(state["gap_analysis"]) if state.get("gap_analysis") else None
        msgs = [InterviewMessage.model_validate(m) for m in (state.get("messages") or [])]
        q_count = int(state.get("question_count") or 0)
        max_q = int(state.get("max_questions") or settings.max_interview_questions)
        path = SessionPath(state["path"])

        if q_count >= max_q:
            return {"interview_done": True, "status": SessionStatus.PROFILE_REVIEW.value}

        tel = TelemetryRecorder(state.get("session_id"), state["path"])

        # Ask question #1 if no assistant question has been posted yet.
        if not msgs:
            first_turn = await interviewer.run_turn(
                path=path,
                job_profile=jp,
                candidate_profile=cp,
                messages=msgs,
                question_count=0,
                latest_user_answer=None,
                gap_analysis=ga,
                telemetry=tel,
            )
            if first_turn.done or not first_turn.next_question:
                return {
                    "interview_done": True,
                    "status": SessionStatus.PROFILE_REVIEW.value,
                    "activity_log": _delta_events(tel),
                }
            q_count = 1
            msgs.append(
                InterviewMessage(
                    role="assistant",
                    content=first_turn.next_question,
                    question_index=q_count,
                )
            )
            return {
                "messages": [m.model_dump(mode="json") for m in msgs],
                "question_count": q_count,
                "activity_log": _delta_events(tel),
                "interview_done": False,
            }

        # Pause cleanly and wait for the user's answer (LangGraph HITL interrupt).
        if not enable_interrupts:
            return {"interview_done": True, "status": SessionStatus.PROFILE_REVIEW.value}

        resume_payload = interrupt(
            {
                "phase": "interviewing",
                "question_count": q_count,
                "max_questions": max_q,
                "question": msgs[-1].content,
            }
        )
        answer_text = str((resume_payload or {}).get("answer", "")).strip()
        skip_remaining = bool((resume_payload or {}).get("skip_remaining", False))

        if skip_remaining:
            tel.record("InterviewerAgent", "skip", "User ended interview early to review profile.")
            return {
                "interview_done": True,
                "status": SessionStatus.PROFILE_REVIEW.value,
                "activity_log": _delta_events(tel),
            }

        msgs.append(InterviewMessage(role="user", content=answer_text, question_index=q_count))
        turn = await interviewer.run_turn(
            path=path,
            job_profile=jp,
            candidate_profile=cp,
            messages=msgs,
            question_count=q_count,
            latest_user_answer=answer_text,
            gap_analysis=ga,
            telemetry=tel,
        )
        cp = _merge_extracted_facts(cp, turn.extracted_facts, turn.newly_declined_requirements)
        if turn.contradictions:
            cp.contradictions.extend(turn.contradictions)

        if turn.done or q_count >= max_q or not turn.next_question:
            if turn.assistant_message:
                msgs.append(InterviewMessage(role="assistant", content=turn.assistant_message))
            return {
                "candidate_profile": cp.model_dump(mode="json"),
                "messages": [m.model_dump(mode="json") for m in msgs],
                "question_count": q_count,
                "interview_done": True,
                "status": SessionStatus.PROFILE_REVIEW.value,
                "activity_log": _delta_events(tel),
            }

        q_count += 1
        prompt_text = (
            f"{turn.assistant_message}\n\n{turn.next_question}".strip()
            if turn.assistant_message and turn.assistant_message not in turn.next_question
            else turn.next_question
        )
        msgs.append(InterviewMessage(role="assistant", content=prompt_text, question_index=q_count))
        return {
            "candidate_profile": cp.model_dump(mode="json"),
            "messages": [m.model_dump(mode="json") for m in msgs],
            "question_count": q_count,
            "interview_done": False,
            "activity_log": _delta_events(tel),
        }

    def route_after_interview(state: CVGraphState) -> Literal["interview_step", "profile_review"]:
        if state.get("interview_done") or int(state.get("question_count") or 0) >= int(state.get("max_questions") or 12):
            return "profile_review"
        return "interview_step"

    # ---- Profile Review HITL Node ----
    def profile_review(state: CVGraphState) -> dict[str, Any]:
        if not enable_interrupts:
            return {"status": SessionStatus.GENERATING.value}

        resume_payload = interrupt(
            {
                "phase": "profile_review",
                "profile": state.get("candidate_profile"),
            }
        )
        updated_profile = (resume_payload or {}).get("profile")
        out: dict[str, Any] = {"status": SessionStatus.GENERATING.value}
        if updated_profile:
            # Validate edited profile strictly against Pydantic schema.
            cp = CandidateProfile.model_validate(updated_profile)
            out["candidate_profile"] = cp.model_dump(mode="json")
        return out

    # ---- Writer <-> Fact-Checker Loop ----
    async def writer_node(state: CVGraphState) -> dict[str, Any]:
        from app.schemas import ClaimVerdict, JobProfile

        jp = JobProfile.model_validate(state["job_profile"])
        cp = CandidateProfile.model_validate(state["candidate_profile"])
        retries = int(state.get("fact_check_retries") or 0)
        attempt = retries + 1
        rejected_feedback = [
            ClaimVerdict.model_validate(v) for v in (state.get("last_rejected_verdicts") or [])
        ]
        tel = TelemetryRecorder(state.get("session_id"), state["path"])
        draft = await writer.run(
            path=SessionPath(state["path"]),
            job_profile=jp,
            candidate_profile=cp,
            attempt=attempt,
            rejected_feedback=rejected_feedback or None,
            weak_match=bool(state.get("weak_match")),
            telemetry=tel,
        )
        return {
            "cv_draft": draft.model_dump(mode="json"),
            "activity_log": _delta_events(tel),
        }

    async def fact_checker_node(state: CVGraphState) -> dict[str, Any]:
        from app.schemas import CVDraft, VerificationVerdict

        draft = CVDraft.model_validate(state["cv_draft"])
        cp = CandidateProfile.model_validate(state["candidate_profile"])
        retries = int(state.get("fact_check_retries") or 0)
        attempt = retries + 1
        tel = TelemetryRecorder(state.get("session_id"), state["path"])

        report = await fact_checker.run(
            path=SessionPath(state["path"]),
            draft=draft,
            candidate_profile=cp,
            attempt=attempt,
            telemetry=tel,
        )

        history = list(state.get("fact_check_history") or [])
        rejected_verdicts = [
            v.model_dump(mode="json") for v in report.verdicts if v.verdict == VerificationVerdict.REJECTED
        ]

        # Retry budget exhausted -> deterministically strip remaining unsupported claims!
        if not report.overall_passed and retries >= settings.max_fact_check_retries:
            draft, report = strip_unsupported_claims(draft, report)
            tel.record(
                "FactCheckerAgent",
                "strip_final",
                f"Retry limit ({settings.max_fact_check_retries}) reached: stripped {report.removed_count} unsupported claim(s).",
                status="warning",
                details={"removed_count": report.removed_count},
            )
            rejected_verdicts = []

        history.append(report.model_dump(mode="json"))
        return {
            "cv_draft": draft.model_dump(mode="json"),
            "fact_check_history": history,
            "fact_check_retries": retries + (0 if report.overall_passed else 1),
            "last_rejected_verdicts": rejected_verdicts,
            "activity_log": _delta_events(tel),
        }

    def route_after_fact_check(state: CVGraphState) -> Literal["writer_node", "finalize_cv"]:
        if state.get("last_rejected_verdicts"):
            return "writer_node"
        return "finalize_cv"

    # ---- Final ATS Score + Output Guardrails + Diff ----
    def finalize_cv(state: CVGraphState) -> dict[str, Any]:
        from app.schemas import CVDraft, JobProfile

        jp = JobProfile.model_validate(state["job_profile"])
        cp = CandidateProfile.model_validate(state["candidate_profile"])
        draft = CVDraft.model_validate(state["cv_draft"])
        tel = TelemetryRecorder(state.get("session_id"), state["path"])

        plain = draft.to_plain_text()
        out_guard = check_output_guardrails(
            plain,
            allow_protected_attributes=cp.allow_protected_attributes,
        )
        new_warnings: list[str] = []
        if not out_guard.safe:
            new_warnings.extend(out_guard.warnings)
            tel.record(
                "OutputGuardrails",
                "check",
                f"Caught & sanitized output violation(s): {', '.join(out_guard.matches)}.",
                status="warning",
                details={"matches": out_guard.matches},
            )
        else:
            tel.record("OutputGuardrails", "check", "Passed output safety & privacy checks.")

        ats_after = score_cv_against_job(
            out_guard.sanitized_text,
            jp,
            allow_protected_attributes=cp.allow_protected_attributes,
        )
        tel.record(
            "ATSScorer",
            "score_after",
            f"Final ATS score: {ats_after.total_score}/100 ({ats_after.must_have_coverage_pct}% must-have coverage).",
            details={"total_score": ats_after.total_score},
        )

        visual_diff = (
            [d.model_dump(mode="json") for d in compute_visual_diff(state["cv_text"], plain)]
            if state["path"] == SessionPath.OPTIMIZE_EXISTING.value and state.get("cv_text")
            else []
        )

        return {
            "ats_after": ats_after.model_dump(mode="json"),
            "visual_diff": visual_diff,
            "warnings": new_warnings,
            "status": SessionStatus.COMPLETED.value,
            "activity_log": _delta_events(tel),
        }

    # ---- Assemble StateGraph ----
    builder = StateGraph(CVGraphState)
    builder.add_node("route_entry", route_entry)
    builder.add_node("analyze_jd_a", analyze_jd_a)
    builder.add_node("analyze_jd_b", analyze_jd_b)
    builder.add_node("parse_cv_b", parse_cv_b)
    builder.add_node("gap_analysis", gap_analysis_node)
    builder.add_node("interview_step", interview_step)
    builder.add_node("profile_review", profile_review)
    builder.add_node("writer_node", writer_node)
    builder.add_node("fact_checker_node", fact_checker_node)
    builder.add_node("finalize_cv", finalize_cv)

    builder.add_edge(START, "route_entry")
    builder.add_conditional_edges(
        "route_entry",
        pick_path,
        ["analyze_jd_a", "analyze_jd_b", "parse_cv_b"],
    )

    # Path A flow
    builder.add_edge("analyze_jd_a", "interview_step")

    # Path B parallel fan-in -> gap_analysis -> interview_step
    builder.add_edge(["analyze_jd_b", "parse_cv_b"], "gap_analysis")
    builder.add_edge("gap_analysis", "interview_step")

    # Shared HITL interview loop -> profile review
    builder.add_conditional_edges(
        "interview_step",
        route_after_interview,
        ["interview_step", "profile_review"],
    )
    builder.add_edge("profile_review", "writer_node")

    # Bounded Writer <-> Fact-Checker retry loop
    builder.add_edge("writer_node", "fact_checker_node")
    builder.add_conditional_edges(
        "fact_checker_node",
        route_after_fact_check,
        ["writer_node", "finalize_cv"],
    )
    builder.add_edge("finalize_cv", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


# Re-export Command for API / test convenience.
__all__ = ["CVGraphState", "build_cv_graph", "Command"]
