"""Unit tests for deterministic ATS scoring, visual diff, and PDF/DOCX rendering."""

from __future__ import annotations

from io import BytesIO

import pymupdf
from docx import Document

from app.rendering import render_cv_docx, render_cv_pdf
from app.schemas import (
    CVDraft,
    DraftBullet,
    DraftCertification,
    DraftEducation,
    DraftExperience,
    DraftSkill,
    JobProfile,
    TemplateName,
)
from app.scoring import compute_visual_diff, score_cv_against_job


def _sample_draft() -> CVDraft:
    return CVDraft(
        full_name="Ayesha Khan",
        headline="Backend Python Engineer",
        email="ayesha.synthetic@example.com",
        location="Lahore",
        summary="Backend Engineer experienced in Python, FastAPI, PostgreSQL, and Docker REST APIs.",
        summary_source_fact_ids=["cv_skill_1"],
        skills=[
            DraftSkill(name="Python", category="Languages", source_fact_ids=["cv_skill_1"]),
            DraftSkill(name="FastAPI", category="Frameworks", source_fact_ids=["cv_skill_1"]),
            DraftSkill(name="PostgreSQL", category="Databases", source_fact_ids=["cv_skill_1"]),
            DraftSkill(name="Docker", category="Tools", source_fact_ids=["int_q1_1"]),
        ],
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
                        text="Built FastAPI REST APIs serving 5,000 requests/day with PostgreSQL.",
                        source_fact_ids=["cv_exp_1_b1"],
                    ),
                    DraftBullet(
                        bullet_id="b2",
                        text="Containerized backend services with Docker for local and staging runs.",
                        source_fact_ids=["int_q1_1"],
                    ),
                ],
            )
        ],
        education=[
            DraftEducation(
                entry_id="edu_1",
                institution="FAST-NUCES",
                degree="BS Computer Science",
                start_date="2019",
                end_date="2023",
            )
        ],
        certifications=[
            DraftCertification(
                entry_id="cert_1",
                name="AWS Cloud Practitioner",
                issuer="AWS",
                date="2024",
            )
        ],
    )


def _sample_job() -> JobProfile:
    return JobProfile(
        is_valid_jd=True,
        role_title="Backend Engineer",
        must_have_skills=["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes"],
        nice_to_have_skills=["AWS", "Redis"],
        ats_keywords=["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes", "AWS", "Redis"],
    )


def test_ats_scorer_deterministic_and_accurate() -> None:
    text = _sample_draft().to_plain_text()
    r1 = score_cv_against_job(text, _sample_job())
    r2 = score_cv_against_job(text, _sample_job())
    assert r1 == r2
    assert r1.must_have_coverage_pct == 80.0  # 4/5 must-haves present (missing Kubernetes)
    assert "Kubernetes" in r1.missing_keywords
    assert "Python" in r1.matched_keywords
    assert "AWS" in r1.matched_keywords
    assert len(r1.sections_found) == 4


def test_ats_scorer_penalizes_protected_attributes() -> None:
    base = _sample_draft().to_plain_text()
    clean_score = score_cv_against_job(base, _sample_job())
    dirty_score = score_cv_against_job(base + "\nDate of Birth: 1998-01-01\nMarital Status: Single", _sample_job())
    assert dirty_score.formatting_score < clean_score.formatting_score


def test_visual_diff_tracks_added_and_removed_lines() -> None:
    diff = compute_visual_diff("Python\nOld bullet line", "Python\nNew stronger bullet line")
    kinds = [d.kind for d in diff]
    assert "equal" in kinds
    assert "remove" in kinds
    assert "add" in kinds


def test_pdf_and_docx_render_both_templates_with_selectable_text() -> None:
    draft = _sample_draft()
    for tmpl in (TemplateName.CLASSIC, TemplateName.MODERN):
        pdf_bytes = render_cv_pdf(draft, template=tmpl)
        assert pdf_bytes.startswith(b"%PDF-")
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            assert doc.page_count in (1, 2)
            extracted = "\n".join(p.get_text() for p in doc)
        for token in ("Ayesha Khan", "PROFESSIONAL SUMMARY", "SKILLS", "EXPERIENCE", "Acme Labs", "FAST-NUCES", "AWS Cloud Practitioner"):
            assert token in extracted

        docx_bytes = render_cv_docx(draft, template=tmpl)
        assert docx_bytes.startswith(b"PK\x03\x04")
        wdoc = Document(BytesIO(docx_bytes))
        assert len(wdoc.tables) == 0  # ATS-friendly: zero layout tables!
        docx_text = "\n".join(p.text for p in wdoc.paragraphs)
        for token in ("Ayesha Khan", "PROFESSIONAL SUMMARY", "SKILLS", "EXPERIENCE", "Acme Labs", "FAST-NUCES", "AWS Cloud Practitioner"):
            assert token in docx_text
