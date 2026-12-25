"""Unit tests for all 6 single-responsibility agents using deterministic mocks."""

from __future__ import annotations

import pytest

from app.agents import (
    CVParserAgent,
    FactCheckerAgent,
    GapAnalystAgent,
    InterviewerAgent,
    JobAnalyzerAgent,
    WriterAgent,
    strip_unsupported_claims,
)
from app.guardrails import GuardrailError
from app.schemas import (
    CVDraft,
    CandidateProfile,
    CertificationItem,
    ClaimVerdict,
    ContradictionFlag,
    DraftBullet,
    DraftCertification,
    DraftEducation,
    DraftExperience,
    DraftSkill,
    EducationItem,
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
    VerificationVerdict,
)
from app.services.llm_client import LLMClient
from app.services.telemetry import TelemetryRecorder


def _profile() -> CandidateProfile:
    return CandidateProfile(
        full_name="Ayesha Khan",
        email="ayesha@example.com",
        location="Lahore",
        experiences=[
            ExperienceItem(
                entry_id="exp_1",
                employer="Acme Labs",
                title="Junior Backend Engineer",
                start_date="2023-01",
                end_date="2025-06",
                source_label="CV: Experience - Acme Labs",
                bullets=[
                    FactRecord(
                        fact_id="cv_exp_1_b1",
                        category="experience",
                        text="Assisted in building FastAPI REST endpoints serving 5,000 requests/day.",
                        source_type=FactSourceType.CV,
                        source_label="CV: Experience - Acme Labs",
                    )
                ],
            )
        ],
        education=[
            EducationItem(
                entry_id="edu_1",
                institution="FAST-NUCES",
                degree="BS Computer Science",
                start_date="2019",
                end_date="2023",
                source_label="CV: Education",
            )
        ],
        certifications=[
            CertificationItem(
                entry_id="cert_1",
                name="AWS Cloud Practitioner",
                issuer="AWS",
                date="2024",
                source_label="CV: Certifications",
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


def _job() -> JobProfile:
    return JobProfile(
        is_valid_jd=True,
        role_title="Senior Backend Engineer",
        seniority="senior",
        must_have_skills=["Python", "FastAPI", "Kubernetes", "Terraform", "AWS"],
        nice_to_have_skills=["Redis"],
        ats_keywords=["Python", "FastAPI", "Kubernetes", "Terraform", "AWS", "Redis"],
    )


async def test_job_analyzer_valid_and_rejected_non_jd() -> None:
    async def mock_valid(role, sys_p, usr_p, cls):
        return _job().model_dump()

    tel = TelemetryRecorder(session_id="s1", path="build_from_scratch")
    jp = await JobAnalyzerAgent(LLMClient(mock_handler=mock_valid)).run("Sample JD", telemetry=tel)
    assert jp.role_title == "Senior Backend Engineer"
    assert tel.events[-1].agent_name == "JobAnalyzerAgent"

    async def mock_invalid(role, sys_p, usr_p, cls):
        return {"is_valid_jd": False, "rejection_reason": "Looks like a cookie recipe."}

    with pytest.raises(GuardrailError) as exc:
        await JobAnalyzerAgent(LLMClient(mock_handler=mock_invalid)).run("Recipe text")
    assert exc.value.http_status == 400


async def test_cv_parser_flags_hallucinated_number_not_in_raw_cv() -> None:
    async def mock_parse(role, sys_p, usr_p, cls):
        prof = _profile()
        # Inject a number (42%) that does NOT exist in the raw CV text below!
        prof.experiences[0].bullets.append(
            FactRecord(
                fact_id="cv_exp_1_b2",
                category="experience",
                text="Reduced latency by 42%.",
                source_type=FactSourceType.CV,
                source_label="CV: Experience - Acme Labs",
            )
        )
        return prof.model_dump()

    raw_cv = "Ayesha Khan. Junior Backend Engineer at Acme Labs (2023-2025). 5,000 requests/day."
    parsed = await CVParserAgent(LLMClient(mock_handler=mock_parse)).run(raw_cv, ["experience"])
    assert any("42%" in w for w in parsed.parser_warnings)


async def test_gap_analyst_strips_bad_fact_ids_and_flags_weak_match() -> None:
    async def mock_gap(role, sys_p, usr_p, cls):
        return GapAnalysis(
            items=[
                GapItem(
                    requirement="Python",
                    priority=RequirementPriority.MUST_HAVE,
                    status=GapStatus.MATCHED,
                    evidence_fact_ids=["cv_skill_1"],
                ),
                GapItem(
                    requirement="Kubernetes",
                    priority=RequirementPriority.MUST_HAVE,
                    status=GapStatus.MATCHED,
                    evidence_fact_ids=["FAKE_ID_999"],  # Should downgrade to missing!
                ),
                GapItem(
                    requirement="Terraform",
                    priority=RequirementPriority.MUST_HAVE,
                    status=GapStatus.MISSING,
                    plausible_to_ask=True,
                ),
                GapItem(
                    requirement="AWS",
                    priority=RequirementPriority.MUST_HAVE,
                    status=GapStatus.MISSING,
                    plausible_to_ask=True,
                ),
            ]
        ).model_dump()

    gap = await GapAnalystAgent(LLMClient(mock_handler=mock_gap)).run(_job(), _profile())
    assert gap.matched_count == 1
    assert gap.missing_count == 3
    assert gap.weak_match is True  # 1/4 must-haves < 40%!


async def test_interviewer_enforces_provenance_contradictions_and_max_limit() -> None:
    async def mock_turn(role, sys_p, usr_p, cls):
        return InterviewerTurnResult(
            extracted_facts=[
                FactRecord(
                    fact_id="raw_1",
                    category="experience",
                    text="Used Docker in CI pipelines.",
                    source_type=FactSourceType.CV,  # Agent must overwrite -> INTERVIEW!
                    source_label="wrong",
                )
            ],
            contradictions=[
                ContradictionFlag(
                    contradiction_id="c1",
                    field_label="Acme Labs start date",
                    existing_value="2023-01",
                    existing_source="CV: Experience",
                    new_value="2022-01",
                    new_source="Interview Q2",
                )
            ],
            next_question="Which cloud services did you use?",
            done=False,
        ).model_dump()

    agent = InterviewerAgent(LLMClient(mock_handler=mock_turn))
    res = await agent.run_turn(
        path=SessionPath.OPTIMIZE_EXISTING,
        job_profile=_job(),
        candidate_profile=_profile(),
        messages=[],
        question_count=5,  # == MAX_GAP_QUESTIONS -> deterministic hard stop!
        latest_user_answer="I used Docker and started in 2022.",
    )
    assert res.extracted_facts[0].source_type == FactSourceType.INTERVIEW
    assert res.extracted_facts[0].source_label == "Interview Q5"
    assert res.extracted_facts[0].fact_id.startswith("int_")
    assert len(res.contradictions) == 1
    assert res.done is True
    assert res.next_question is None


async def test_writer_locks_path_b_immutable_fields_and_contacts() -> None:
    async def mock_write(role, sys_p, usr_p, cls):
        return CVDraft(
            full_name="Dr. Fake Name",
            email="fake@hacker.test",
            summary="Backend engineer using Python and FastAPI.",
            summary_source_fact_ids=["cv_skill_1"],
            experiences=[
                DraftExperience(
                    entry_id="exp_1",
                    employer="Google",  # Attempted drift!
                    title="Principal Architect",  # Attempted drift!
                    start_date="2015-01",
                    end_date="2025-06",
                    bullets=[
                        DraftBullet(
                            bullet_id="b1",
                            text="Assisted in building FastAPI REST endpoints serving 5,000 requests/day.",
                            source_fact_ids=["cv_exp_1_b1"],
                        )
                    ],
                )
            ],
            education=[
                DraftEducation(entry_id="edu_1", institution="MIT", degree="PhD CS", start_date="2010", end_date="2015")
            ],
            certifications=[
                DraftCertification(entry_id="cert_1", name="Fake Cert", issuer="Fake", date="2099")
            ],
        ).model_dump()

    draft = await WriterAgent(LLMClient(mock_handler=mock_write)).run(
        path=SessionPath.OPTIMIZE_EXISTING,
        job_profile=_job(),
        candidate_profile=_profile(),
    )
    # Programmatic lock restores original contact + immutable identity fields.
    assert draft.full_name == "Ayesha Khan"
    assert draft.email == "ayesha@example.com"
    assert draft.experiences[0].employer == "Acme Labs"
    assert draft.experiences[0].title == "Junior Backend Engineer"
    assert draft.education[0].institution == "FAST-NUCES"
    assert draft.education[0].degree == "BS Computer Science"
    assert draft.certifications[0].name == "AWS Cloud Practitioner"


async def test_fact_checker_catches_planted_fabrications_and_strips_on_final() -> None:
    draft = CVDraft(
        full_name="Ayesha Khan",
        summary="Backend engineer experienced with Python and FastAPI.",
        summary_source_fact_ids=["cv_skill_1"],
        experiences=[
            DraftExperience(
                entry_id="exp_1",
                employer="Acme Labs",
                title="Junior Backend Engineer",
                start_date="2023-01",
                end_date="2025-06",
                bullets=[
                    DraftBullet(
                        bullet_id="b_ok",
                        text="Assisted with FastAPI REST endpoints serving 5k requests/day.",
                        source_fact_ids=["cv_exp_1_b1"],
                    ),
                    DraftBullet(
                        bullet_id="b_bad_num",
                        text="Increased API throughput by 300% using FastAPI.",
                        source_fact_ids=["cv_exp_1_b1"],
                    ),
                    DraftBullet(
                        bullet_id="b_no_src",
                        text="Deployed Kubernetes clusters globally.",
                        source_fact_ids=["DOES_NOT_EXIST"],
                    ),
                    DraftBullet(
                        bullet_id="b_inflated",
                        text="Led the entire engineering department on FastAPI.",
                        source_fact_ids=["cv_exp_1_b1"],
                    ),
                ],
            )
        ],
        skills=[DraftSkill(name="Python", source_fact_ids=["cv_skill_1"])],
    )

    async def mock_verifier(role, sys_p, usr_p, cls):
        assert role == "verifier"
        return {
            "verdicts": [
                ClaimVerdict(
                    claim_id="summary",
                    section="summary",
                    claim_text="summary",
                    verdict=VerificationVerdict.SUPPORTED,
                    reason="Entailed by skills.",
                    check_source="llm_verifier",
                ).model_dump(),
                ClaimVerdict(
                    claim_id="b_ok",
                    section="experience:Acme Labs",
                    claim_text="b_ok",
                    verdict=VerificationVerdict.SUPPORTED,
                    reason="5k matches 5,000.",
                    check_source="llm_verifier",
                ).model_dump(),
                ClaimVerdict(
                    claim_id="b_inflated",
                    section="experience:Acme Labs",
                    claim_text="b_inflated",
                    verdict=VerificationVerdict.REJECTED,
                    reason="Source says 'Assisted', not 'Led the entire engineering department'.",
                    check_source="llm_verifier",
                ).model_dump(),
                ClaimVerdict(
                    claim_id="skill_1",
                    section="skills",
                    claim_text="Python",
                    verdict=VerificationVerdict.SUPPORTED,
                    reason="Listed in cv_skill_1.",
                    check_source="llm_verifier",
                ).model_dump(),
            ]
        }

    tel = TelemetryRecorder(session_id="fc-test", path="optimize_existing")
    report = await FactCheckerAgent(LLMClient(mock_handler=mock_verifier)).run(
        path=SessionPath.OPTIMIZE_EXISTING,
        draft=draft,
        candidate_profile=_profile(),
        attempt=1,
        telemetry=tel,
    )
    assert report.overall_passed is False
    assert report.rejected_count == 3
    assert len(report.numeric_check_failures) == 1
    assert "300%" in report.numeric_check_failures[0]

    # On final retry exhaustion, strip every unsupported claim deterministically!
    cleaned_draft, final_report = strip_unsupported_claims(draft, report)
    assert final_report.overall_passed is True
    assert final_report.removed_count == 3
    remaining_ids = [b.bullet_id for b in cleaned_draft.experiences[0].bullets]
    assert remaining_ids == ["b_ok"]
