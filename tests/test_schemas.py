"""Unit tests for Pydantic v2 schemas and CandidateProfile provenance helpers."""

from __future__ import annotations

from app.schemas import (
    CVDraft,
    CandidateProfile,
    CertificationItem,
    DraftBullet,
    DraftExperience,
    DraftSkill,
    EducationItem,
    ExperienceItem,
    FactRecord,
    FactSourceType,
)


def _sample_profile() -> CandidateProfile:
    return CandidateProfile(
        full_name="Ayesha Khan",
        email="ayesha.synthetic@example.com",
        experiences=[
            ExperienceItem(
                entry_id="exp_1",
                employer="Acme Labs",
                title="Backend Engineer",
                start_date="2022-01",
                end_date="2025-06",
                source_label="CV: Experience - Acme Labs",
                bullets=[
                    FactRecord(
                        fact_id="cv_exp_1_b1",
                        category="experience",
                        text="Built FastAPI services handling 10k requests/day.",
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
                start_date="2018",
                end_date="2022",
                source_label="CV: Education",
            )
        ],
        certifications=[
            CertificationItem(
                entry_id="cert_1",
                name="AWS Cloud Practitioner",
                issuer="AWS",
                date="2023",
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


def test_all_fact_map_includes_meta_and_bullets() -> None:
    profile = _sample_profile()
    fact_map = profile.all_fact_map()
    assert "cv_exp_1_b1" in fact_map
    assert "exp_1_meta" in fact_map
    assert "edu_1_meta" in fact_map
    assert "cert_1_meta" in fact_map
    assert "cv_skill_1" in fact_map
    assert fact_map["exp_1_meta"].immutable is True


def test_immutable_snapshot_captures_path_b_locked_fields() -> None:
    snap = _sample_profile().immutable_snapshot()
    assert snap["exp_1"]["employer"] == "Acme Labs"
    assert snap["exp_1"]["title"] == "Backend Engineer"
    assert snap["edu_1"]["degree"] == "BS Computer Science"
    assert snap["cert_1"]["name"] == "AWS Cloud Practitioner"


def test_cv_draft_plain_text_contains_expected_sections() -> None:
    draft = CVDraft(
        full_name="Ayesha Khan",
        headline="Backend Engineer",
        summary="Python backend engineer focused on reliable APIs.",
        summary_source_fact_ids=["cv_exp_1_b1"],
        skills=[DraftSkill(name="FastAPI", source_fact_ids=["cv_skill_1"])],
        experiences=[
            DraftExperience(
                entry_id="exp_1",
                employer="Acme Labs",
                title="Backend Engineer",
                start_date="2022-01",
                end_date="2025-06",
                bullets=[
                    DraftBullet(
                        bullet_id="b1",
                        text="Built FastAPI services handling 10k requests/day.",
                        source_fact_ids=["cv_exp_1_b1"],
                    )
                ],
            )
        ],
    )
    plain = draft.to_plain_text()
    for token in ("Ayesha Khan", "SUMMARY", "SKILLS", "FastAPI", "EXPERIENCE", "Acme Labs"):
        assert token in plain
