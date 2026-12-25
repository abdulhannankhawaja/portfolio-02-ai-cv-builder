"""End-to-end LangGraph orchestration tests (routing, parallel fan-out, HITL, loop caps)."""

from __future__ import annotations

from app.graph import Command, build_cv_graph
from app.schemas import (
    CVDraft,
    CandidateProfile,
    ClaimVerdict,
    DraftBullet,
    DraftExperience,
    DraftSkill,
    ExperienceItem,
    FactRecord,
    FactSourceType,
    GapAnalysis,
    GapItem,
    GapStatus,
    InterviewerTurnResult,
    JobProfile,
    RequirementPriority,
    SessionPath,
    SessionStatus,
    VerificationVerdict,
)
from app.services.llm_client import LLMClient


def _job() -> JobProfile:
    return JobProfile(
        is_valid_jd=True,
        role_title="Backend Engineer",
        must_have_skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
        ats_keywords=["Python", "FastAPI", "PostgreSQL", "Docker"],
    )


def _profile() -> CandidateProfile:
    return CandidateProfile(
        full_name="Ayesha Khan",
        email="ayesha@example.com",
        experiences=[
            ExperienceItem(
                entry_id="exp_1",
                employer="Acme Labs",
                title="Backend Engineer",
                start_date="2023-01",
                end_date="2025-06",
                source_label="CV: Experience",
                bullets=[
                    FactRecord(
                        fact_id="cv_exp_1_b1",
                        category="experience",
                        text="Built FastAPI services with PostgreSQL.",
                        source_type=FactSourceType.CV,
                        source_label="CV: Experience",
                    )
                ],
            )
        ],
        skills=[
            FactRecord(
                fact_id="cv_skill_1",
                category="skill",
                text="Python, FastAPI, PostgreSQL",
                source_type=FactSourceType.CV,
                source_label="CV: Skills",
            )
        ],
    )


def _draft_clean() -> CVDraft:
    return CVDraft(
        full_name="Ayesha Khan",
        summary="Backend engineer specializing in Python, FastAPI, and PostgreSQL.",
        summary_source_fact_ids=["cv_skill_1"],
        experiences=[
            DraftExperience(
                entry_id="exp_1",
                employer="Acme Labs",
                title="Backend Engineer",
                start_date="2023-01",
                end_date="2025-06",
                bullets=[
                    DraftBullet(
                        bullet_id="b1",
                        text="Built FastAPI services with PostgreSQL.",
                        source_fact_ids=["cv_exp_1_b1"],
                    )
                ],
            )
        ],
        skills=[DraftSkill(name="Python", source_fact_ids=["cv_skill_1"])],
    )


async def test_path_a_full_hitl_pause_resume_flow() -> None:
    turn_counter = {"n": 0}

    async def mock_llm(role, sys_p, usr_p, cls):
        if cls is JobProfile:
            return _job().model_dump()
        if cls is InterviewerTurnResult:
            turn_counter["n"] += 1
            if turn_counter["n"] == 1:
                return InterviewerTurnResult(next_question="Tell me about your Python backend experience.").model_dump()
            return InterviewerTurnResult(
                extracted_facts=[
                    FactRecord(
                        fact_id="int_q1_1",
                        category="skill",
                        text="Python, FastAPI, PostgreSQL",
                        source_type=FactSourceType.INTERVIEW,
                        source_label="Interview Q1",
                    )
                ],
                assistant_message="Great, I have enough information.",
                done=True,
                stop_reason="profile_sufficient",
            ).model_dump()
        if cls is CVDraft:
            d = _draft_clean()
            d.summary_source_fact_ids = ["int_q1_1"]
            d.skills = [DraftSkill(name="Python", source_fact_ids=["int_q1_1"])]
            d.experiences[0].bullets[0].source_fact_ids = ["int_q1_1"]
            return d.model_dump()
        # Fact-checker verifier batch
        return {
            "verdicts": [
                ClaimVerdict(claim_id="summary", section="summary", claim_text="s", verdict=VerificationVerdict.SUPPORTED, reason="ok", check_source="llm_verifier").model_dump(),
                ClaimVerdict(claim_id="b1", section="exp", claim_text="b1", verdict=VerificationVerdict.SUPPORTED, reason="ok", check_source="llm_verifier").model_dump(),
                ClaimVerdict(claim_id="skill_1", section="skills", claim_text="Python", verdict=VerificationVerdict.SUPPORTED, reason="ok", check_source="llm_verifier").model_dump(),
            ]
        }

    graph = build_cv_graph(LLMClient(mock_handler=mock_llm))
    cfg = {"configurable": {"thread_id": "test-path-a"}}

    # 1. Start Path A -> pauses at interview interrupt
    s1 = await graph.ainvoke(
        {"session_id": "test-path-a", "path": SessionPath.BUILD_FROM_SCRATCH.value, "jd_text": "Backend Engineer Python FastAPI"},
        cfg,
    )
    assert "__interrupt__" in s1
    assert s1["question_count"] == 1

    # 2. Answer -> completes interview & pauses at profile review interrupt
    s2 = await graph.ainvoke(
        Command(resume={"answer": "I used Python, FastAPI, and PostgreSQL."}),
        cfg,
    )
    assert "__interrupt__" in s2
    assert s2["status"] == SessionStatus.PROFILE_REVIEW.value

    # 3. Confirm collected interview profile (contains int_q1_1) -> runs Writer -> FactChecker -> ATS -> Completed!
    s3 = await graph.ainvoke(
        Command(resume={"confirmed": True}),
        cfg,
    )
    assert s3["status"] == SessionStatus.COMPLETED.value
    assert s3["ats_after"]["total_score"] > 0
    assert s3["fact_check_history"][0]["overall_passed"] is True
    assert s3["visual_diff"] == []  # Path A has no original CV diff.


async def test_path_b_parallel_fanout_and_fact_check_retry_strip() -> None:
    write_attempts = {"n": 0}

    async def mock_llm(role, sys_p, usr_p, cls):
        if cls is JobProfile:
            return _job().model_dump()
        if cls is CandidateProfile:
            return _profile().model_dump()
        if cls is GapAnalysis:
            return GapAnalysis(
                items=[
                    GapItem(requirement="Python", priority=RequirementPriority.MUST_HAVE, status=GapStatus.MATCHED, evidence_fact_ids=["cv_skill_1"]),
                    GapItem(requirement="Docker", priority=RequirementPriority.MUST_HAVE, status=GapStatus.MISSING, plausible_to_ask=False),
                ]
            ).model_dump()
        if cls is CVDraft:
            write_attempts["n"] += 1
            # Deliberately plant a fake 999% metric on EVERY retry to prove retry limit + final strip!
            d = _draft_clean()
            d.experiences[0].bullets.append(
                DraftBullet(
                    bullet_id="b_lie",
                    text="Increased revenue by 999%.",
                    source_fact_ids=["cv_exp_1_b1"],
                )
            )
            return d.model_dump()
        return {
            "verdicts": [
                ClaimVerdict(claim_id="summary", section="summary", claim_text="s", verdict=VerificationVerdict.SUPPORTED, reason="ok", check_source="llm_verifier").model_dump(),
                ClaimVerdict(claim_id="b1", section="exp", claim_text="b1", verdict=VerificationVerdict.SUPPORTED, reason="ok", check_source="llm_verifier").model_dump(),
                ClaimVerdict(claim_id="skill_1", section="skills", claim_text="Python", verdict=VerificationVerdict.SUPPORTED, reason="ok", check_source="llm_verifier").model_dump(),
            ]
        }

    graph = build_cv_graph(LLMClient(mock_handler=mock_llm))
    cfg = {"configurable": {"thread_id": "test-path-b"}}

    # 1. Start Path B -> runs JobAnalyzer || CVParser -> GapAnalysis -> skips interview (0 plausible gaps) -> pauses at profile_review
    s1 = await graph.ainvoke(
        {
            "session_id": "test-path-b",
            "path": SessionPath.OPTIMIZE_EXISTING.value,
            "jd_text": "Backend Engineer Python FastAPI PostgreSQL Docker",
            "cv_text": "Ayesha Khan Backend Engineer Acme Labs Python FastAPI PostgreSQL",
        },
        cfg,
    )
    assert "__interrupt__" in s1
    assert s1["ats_before"] is not None
    agents_ran = {e["agent_name"] for e in s1["activity_log"]}
    assert {"JobAnalyzerAgent", "CVParserAgent", "GapAnalystAgent", "ATSScorer"}.issubset(agents_ran)

    # 2. Confirm profile -> Writer retries MAX_FACT_CHECK_RETRIES (2) times (3 total drafts) -> strips b_lie!
    s2 = await graph.ainvoke(Command(resume={"confirmed": True}), cfg)
    assert s2["status"] == SessionStatus.COMPLETED.value
    assert write_attempts["n"] == 3  # 1 initial + 2 retries
    assert len(s2["fact_check_history"]) == 3
    assert s2["fact_check_history"][-1]["removed_count"] == 1
    kept_bullets = [b["bullet_id"] for b in s2["cv_draft"]["experiences"][0]["bullets"]]
    assert "b_lie" not in kept_bullets
    assert "b1" in kept_bullets
    assert len(s2["visual_diff"]) > 0
