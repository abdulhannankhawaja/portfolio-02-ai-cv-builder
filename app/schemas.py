"""Pydantic v2 schemas for API requests/responses and every agent hand-off.

Structured outputs ensure no agent has to parse free-form text from another
agent, and every claim in the final CV carries explicit `source_fact_ids`
pointing back to a user-provided fact in `CandidateProfile`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class SessionPath(str, Enum):
    BUILD_FROM_SCRATCH = "build_from_scratch"  # Path A
    OPTIMIZE_EXISTING = "optimize_existing"    # Path B


class SessionStatus(str, Enum):
    INTERVIEWING = "interviewing"
    PROFILE_REVIEW = "profile_review"
    GENERATING = "generating"
    COMPLETED = "completed"
    ERROR = "error"


class RequirementPriority(str, Enum):
    MUST_HAVE = "must_have"
    NICE_TO_HAVE = "nice_to_have"


class GapStatus(str, Enum):
    MATCHED = "matched"
    TRANSFERABLE = "transferable"
    MISSING = "missing"


class FactSourceType(str, Enum):
    CV = "cv"
    INTERVIEW = "interview"
    USER_EDIT = "user_edit"


class VerificationVerdict(str, Enum):
    SUPPORTED = "supported"
    REJECTED = "rejected"
    REMOVED = "removed"


class TemplateName(str, Enum):
    CLASSIC = "classic"
    MODERN = "modern"


# ---------------------------------------------------------------------------
# Parsing Models
# ---------------------------------------------------------------------------

class HiddenSpanFinding(BaseModel):
    """Suspicious hidden/low-contrast/tiny text found inside an uploaded file."""

    page: int = Field(ge=1)
    reason: str
    preview_redacted: str = Field(max_length=160)


class ParsedDocument(BaseModel):
    """Output of the deterministic file parsing layer (never contains raw binary)."""

    file_format: Literal["pdf", "docx", "txt", "md", "pasted"]
    text: str
    page_count: int = Field(default=1, ge=1)
    char_count: int = Field(default=0, ge=0)
    two_column_detected: bool = False
    tables_extracted: int = Field(default=0, ge=0)
    hidden_text_detected: bool = False
    hidden_findings: list[HiddenSpanFinding] = Field(default_factory=list)
    injection_detected: bool = False
    injection_matches: list[str] = Field(default_factory=list)
    section_hints: list[str] = Field(default_factory=list)
    layout_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent 1 Output: JobProfile
# ---------------------------------------------------------------------------

class JobProfile(BaseModel):
    """Structured analysis of the target job description."""

    is_valid_jd: bool = True
    rejection_reason: str | None = None
    role_title: str = ""
    seniority: str = "unspecified"
    domain: str = ""
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    ats_keywords: list[str] = Field(default_factory=list)
    min_years_experience: int | None = Field(default=None, ge=0, le=50)
    education_requirements: list[str] = Field(default_factory=list)
    certifications_mentioned: list[str] = Field(default_factory=list)
    clarity_score: float = Field(default=1.0, ge=0.0, le=1.0)
    jd_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent 2 Output & Shared Truth Store: CandidateProfile
# ---------------------------------------------------------------------------

class FactRecord(BaseModel):
    """Atomic traceable fact sourced from the user's CV, interview, or edit."""

    fact_id: str = Field(..., min_length=1, max_length=64)
    category: Literal[
        "contact",
        "summary",
        "experience",
        "education",
        "project",
        "skill",
        "certification",
        "achievement",
        "language",
        "other",
    ]
    text: str = Field(..., min_length=1)
    source_type: FactSourceType
    source_label: str = Field(..., description="e.g. 'CV: Experience - Acme' or 'Interview Q3'")
    immutable: bool = Field(
        default=False,
        description="True for employers, titles, dates, degrees, and certifications.",
    )


class ExperienceItem(BaseModel):
    """Single work experience entry with immutable identity metadata."""

    entry_id: str
    employer: str
    title: str
    location: str = ""
    start_date: str = ""
    end_date: str = ""
    bullets: list[FactRecord] = Field(default_factory=list)
    source_label: str = ""


class EducationItem(BaseModel):
    """Single education entry with immutable degree/institution/date fields."""

    entry_id: str
    institution: str
    degree: str
    field_of_study: str = ""
    start_date: str = ""
    end_date: str = ""
    details: list[FactRecord] = Field(default_factory=list)
    source_label: str = ""


class ProjectItem(BaseModel):
    """Single academic, open-source, or personal project."""

    entry_id: str
    name: str
    role: str = ""
    dates: str = ""
    tech_stack: list[str] = Field(default_factory=list)
    bullets: list[FactRecord] = Field(default_factory=list)
    source_label: str = ""


class CertificationItem(BaseModel):
    """Single certification or license (immutable name/issuer/date)."""

    entry_id: str
    name: str
    issuer: str = ""
    date: str = ""
    source_label: str = ""


class ContradictionFlag(BaseModel):
    """Conflict detected between two candidate facts (e.g. CV says 2019, chat says 2020)."""

    contradiction_id: str
    field_label: str
    existing_value: str
    existing_source: str
    new_value: str
    new_source: str
    resolved: bool = False
    resolution_note: str = ""


class CandidateProfile(BaseModel):
    """Verified, source-tracked collection of everything the candidate actually stated."""

    full_name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    links: list[str] = Field(default_factory=list)
    headline: str = ""
    summary_facts: list[FactRecord] = Field(default_factory=list)
    experiences: list[ExperienceItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    certifications: list[CertificationItem] = Field(default_factory=list)
    skills: list[FactRecord] = Field(default_factory=list)
    languages: list[FactRecord] = Field(default_factory=list)
    extra_facts: list[FactRecord] = Field(default_factory=list)
    missing_confirmed: list[str] = Field(
        default_factory=list,
        description="Requirements the candidate explicitly said they do NOT have.",
    )
    contradictions: list[ContradictionFlag] = Field(default_factory=list)
    allow_protected_attributes: bool = False
    parser_warnings: list[str] = Field(default_factory=list)

    def all_fact_map(self) -> dict[str, FactRecord]:
        """Return a flat mapping of every fact_id -> FactRecord for fast provenance checks."""
        facts: dict[str, FactRecord] = {}
        for collection in (self.summary_facts, self.skills, self.languages, self.extra_facts):
            for f in collection:
                facts[f.fact_id] = f
        for exp in self.experiences:
            # Register synthetic identity fact so bullets can reference the role header.
            facts[f"{exp.entry_id}_meta"] = FactRecord(
                fact_id=f"{exp.entry_id}_meta",
                category="experience",
                text=f"{exp.title} at {exp.employer} ({exp.start_date} - {exp.end_date}) {exp.location}".strip(),
                source_type=FactSourceType.CV if "CV" in exp.source_label else FactSourceType.INTERVIEW,
                source_label=exp.source_label or f"Experience: {exp.employer}",
                immutable=True,
            )
            for b in exp.bullets:
                facts[b.fact_id] = b
        for edu in self.education:
            facts[f"{edu.entry_id}_meta"] = FactRecord(
                fact_id=f"{edu.entry_id}_meta",
                category="education",
                text=f"{edu.degree} {edu.field_of_study} at {edu.institution} ({edu.start_date} - {edu.end_date})".strip(),
                source_type=FactSourceType.CV if "CV" in edu.source_label else FactSourceType.INTERVIEW,
                source_label=edu.source_label or f"Education: {edu.institution}",
                immutable=True,
            )
            for d in edu.details:
                facts[d.fact_id] = d
        for proj in self.projects:
            stack = ", ".join(proj.tech_stack)
            facts[f"{proj.entry_id}_meta"] = FactRecord(
                fact_id=f"{proj.entry_id}_meta",
                category="project",
                text=f"{proj.name} {proj.role} ({proj.dates}) {stack}".strip(),
                source_type=FactSourceType.CV if "CV" in proj.source_label else FactSourceType.INTERVIEW,
                source_label=proj.source_label or f"Project: {proj.name}",
                immutable=False,
            )
            for b in proj.bullets:
                facts[b.fact_id] = b
        for cert in self.certifications:
            facts[f"{cert.entry_id}_meta"] = FactRecord(
                fact_id=f"{cert.entry_id}_meta",
                category="certification",
                text=f"{cert.name} {cert.issuer} ({cert.date})".strip(),
                source_type=FactSourceType.CV if "CV" in cert.source_label else FactSourceType.INTERVIEW,
                source_label=cert.source_label or f"Certification: {cert.name}",
                immutable=True,
            )
        return facts

    def immutable_snapshot(self) -> dict[str, dict[str, str]]:
        """Capture immutable employers, titles, dates, degrees, and certifications."""
        snap: dict[str, dict[str, str]] = {}
        for exp in self.experiences:
            snap[exp.entry_id] = {
                "kind": "experience",
                "employer": exp.employer,
                "title": exp.title,
                "start_date": exp.start_date,
                "end_date": exp.end_date,
            }
        for edu in self.education:
            snap[edu.entry_id] = {
                "kind": "education",
                "institution": edu.institution,
                "degree": edu.degree,
                "start_date": edu.start_date,
                "end_date": edu.end_date,
            }
        for cert in self.certifications:
            snap[cert.entry_id] = {
                "kind": "certification",
                "name": cert.name,
                "issuer": cert.issuer,
                "date": cert.date,
            }
        return snap


# ---------------------------------------------------------------------------
# Agent 3 Output: GapAnalysis (Path B)
# ---------------------------------------------------------------------------

class GapItem(BaseModel):
    """Comparison of a single JD requirement against the candidate's profile."""

    requirement: str
    priority: RequirementPriority
    status: GapStatus
    evidence_fact_ids: list[str] = Field(default_factory=list)
    evidence_note: str = ""
    plausible_to_ask: bool = False
    suggested_question: str = ""


class GapAnalysis(BaseModel):
    """Full Path B match & gap analysis with honest fit assessment."""

    items: list[GapItem] = Field(default_factory=list)
    matched_count: int = 0
    transferable_count: int = 0
    missing_count: int = 0
    plausible_gaps: list[str] = Field(default_factory=list)
    weak_match: bool = False
    fit_summary: str = ""


# ---------------------------------------------------------------------------
# Agent 4 Output: InterviewerTurnResult
# ---------------------------------------------------------------------------

class InterviewMessage(BaseModel):
    """Single message persisted in the interview chat transcript."""

    role: Literal["assistant", "user"]
    content: str
    question_index: int | None = None
    timestamp: str = Field(default_factory=utc_now_iso)


class InterviewerTurnResult(BaseModel):
    """Structured output returned by `InterviewerAgent` on each turn."""

    extracted_facts: list[FactRecord] = Field(default_factory=list)
    newly_declined_requirements: list[str] = Field(default_factory=list)
    contradictions: list[ContradictionFlag] = Field(default_factory=list)
    off_topic: bool = False
    refusal_detected: bool = False
    follow_up_needed: bool = False
    covered_topics: list[str] = Field(default_factory=list)
    next_question: str | None = None
    assistant_message: str = ""
    done: bool = False
    stop_reason: str | None = None


# ---------------------------------------------------------------------------
# Agent 5 Output: CVDraft (shared source for PDF & DOCX rendering)
# ---------------------------------------------------------------------------

class DraftBullet(BaseModel):
    """Single CV bullet traceable to one or more `CandidateProfile` fact IDs."""

    bullet_id: str
    text: str
    source_fact_ids: list[str] = Field(default_factory=list)


class DraftExperience(BaseModel):
    entry_id: str
    employer: str
    title: str
    location: str = ""
    start_date: str = ""
    end_date: str = ""
    bullets: list[DraftBullet] = Field(default_factory=list)


class DraftEducation(BaseModel):
    entry_id: str
    institution: str
    degree: str
    field_of_study: str = ""
    start_date: str = ""
    end_date: str = ""
    details: list[DraftBullet] = Field(default_factory=list)


class DraftProject(BaseModel):
    entry_id: str
    name: str
    role: str = ""
    dates: str = ""
    tech_stack: list[str] = Field(default_factory=list)
    bullets: list[DraftBullet] = Field(default_factory=list)


class DraftCertification(BaseModel):
    entry_id: str
    name: str
    issuer: str = ""
    date: str = ""


class DraftSkill(BaseModel):
    name: str
    category: str = "Core Skills"
    source_fact_ids: list[str] = Field(default_factory=list)


class ChangeLogEntry(BaseModel):
    """Path B record explaining every optimization change and why it was made."""

    section: str
    change_type: Literal["reordered", "rephrased", "emphasized", "added_from_interview", "condensed", "removed"]
    before: str = ""
    after: str = ""
    reason: str


class CVDraft(BaseModel):
    """Complete structured CV draft consumed identically by PDF & DOCX renderers."""

    full_name: str = ""
    headline: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    links: list[str] = Field(default_factory=list)
    summary: str = ""
    summary_source_fact_ids: list[str] = Field(default_factory=list)
    section_order: list[str] = Field(
        default_factory=lambda: ["summary", "skills", "experience", "projects", "education", "certifications", "languages"]
    )
    experiences: list[DraftExperience] = Field(default_factory=list)
    projects: list[DraftProject] = Field(default_factory=list)
    education: list[DraftEducation] = Field(default_factory=list)
    certifications: list[DraftCertification] = Field(default_factory=list)
    skills: list[DraftSkill] = Field(default_factory=list)
    languages: list[DraftSkill] = Field(default_factory=list)
    honest_fit_note: str = ""
    change_log: list[ChangeLogEntry] = Field(default_factory=list)

    def to_plain_text(self) -> str:
        """Flatten draft into clean plain text for ATS scoring, diffing, and checks."""
        parts: list[str] = []
        if self.full_name:
            parts.append(self.full_name)
        if self.headline:
            parts.append(self.headline)
        contact = " | ".join(x for x in [self.email, self.phone, self.location, *self.links] if x)
        if contact:
            parts.append(contact)
        if self.summary:
            parts.extend(["SUMMARY", self.summary])
        if self.skills:
            parts.append("SKILLS")
            parts.append(", ".join(s.name for s in self.skills))
        if self.experiences:
            parts.append("EXPERIENCE")
            for exp in self.experiences:
                parts.append(f"{exp.title} | {exp.employer} | {exp.start_date} - {exp.end_date}".strip())
                parts.extend(f"- {b.text}" for b in exp.bullets)
        if self.projects:
            parts.append("PROJECTS")
            for proj in self.projects:
                parts.append(f"{proj.name} ({proj.dates}) {', '.join(proj.tech_stack)}".strip())
                parts.extend(f"- {b.text}" for b in proj.bullets)
        if self.education:
            parts.append("EDUCATION")
            for edu in self.education:
                parts.append(f"{edu.degree} {edu.field_of_study} | {edu.institution} | {edu.start_date} - {edu.end_date}".strip())
                parts.extend(f"- {d.text}" for d in edu.details)
        if self.certifications:
            parts.append("CERTIFICATIONS")
            for cert in self.certifications:
                parts.append(f"{cert.name} | {cert.issuer} | {cert.date}".strip())
        if self.languages:
            parts.append("LANGUAGES")
            parts.append(", ".join(l.name for l in self.languages))
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Agent 6 Output: FactCheckReport
# ---------------------------------------------------------------------------

class ClaimVerdict(BaseModel):
    """Individual claim verdict shown in the Agent Activity panel."""

    claim_id: str
    section: str
    claim_text: str
    cited_fact_ids: list[str] = Field(default_factory=list)
    verdict: VerificationVerdict
    reason: str
    check_source: Literal["deterministic", "llm_verifier", "strip_final"]


class FactCheckReport(BaseModel):
    """Aggregated verification result for one Writer draft attempt."""

    attempt: int = Field(default=1, ge=1)
    overall_passed: bool
    supported_count: int = 0
    rejected_count: int = 0
    removed_count: int = 0
    immutable_fields_intact: bool = True
    numeric_check_failures: list[str] = Field(default_factory=list)
    verdicts: list[ClaimVerdict] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# ATS Scoring & Visual Diff Models
# ---------------------------------------------------------------------------

class ATSReport(BaseModel):
    """Deterministic ATS score breakdown (0-100) for fair before/after comparison."""

    total_score: int = Field(ge=0, le=100)
    keyword_coverage_score: int = Field(ge=0, le=55)
    structure_score: int = Field(ge=0, le=15)
    length_score: int = Field(ge=0, le=10)
    formatting_score: int = Field(ge=0, le=10)
    clarity_score: int = Field(ge=0, le=10)
    must_have_coverage_pct: float = Field(ge=0.0, le=100.0)
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)
    sections_found: list[str] = Field(default_factory=list)
    word_count: int = 0
    recommendations: list[str] = Field(default_factory=list)


class DiffLine(BaseModel):
    """Single line in the Path B visual diff."""

    kind: Literal["equal", "add", "remove"]
    text: str


# ---------------------------------------------------------------------------
# Observability & Activity Panel Models
# ---------------------------------------------------------------------------

class AgentActivityEvent(BaseModel):
    """Single step logged for the frontend Agent Activity panel (no PII/secrets)."""

    timestamp: str = Field(default_factory=utc_now_iso)
    agent_name: str
    step: str
    decision: str
    status: Literal["ok", "warning", "rejected", "error"] = "ok"
    latency_ms: int = Field(default=0, ge=0)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    model_used: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class AgentMetricSummary(BaseModel):
    agent_name: str
    calls: int
    error_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_tokens_in: int
    total_tokens_out: int
    avg_cost_usd: float


class MetricsSummary(BaseModel):
    """Aggregated telemetry returned by `GET /api/v1/metrics`."""

    total_events: int
    total_sessions_completed: int
    by_agent: list[AgentMetricSummary] = Field(default_factory=list)
    by_path: dict[str, dict[str, Any]] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# API Request & Response Models
# ---------------------------------------------------------------------------

class ErrorResponse(BaseModel):
    """Consistent error payload returned across all non-2xx responses."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "error_code": "INVALID_JD",
                "message": "The provided text does not appear to be a job description.",
                "details": {"rule": "jd_heuristic"},
            }
        }
    )

    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class AnswerRequest(BaseModel):
    """User reply during Path A or Path B interviewing."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answer": "I built FastAPI microservices using Python and PostgreSQL for 2 years.",
                "skip_remaining": False,
            }
        }
    )

    answer: str = Field(..., max_length=2000)
    skip_remaining: bool = False


class ProfileUpdateRequest(BaseModel):
    """User confirmation/edits from the Profile Review screen before generation."""

    profile: CandidateProfile
    confirmed: bool = True


class GenerateRequest(BaseModel):
    """Options when triggering CV drafting, fact-checking, and file rendering."""

    model_config = ConfigDict(
        json_schema_extra={"example": {"template": "classic"}}
    )

    template: TemplateName = TemplateName.CLASSIC


class FileInfo(BaseModel):
    format: Literal["pdf", "docx"]
    template: TemplateName
    filename: str
    size_bytes: int
    download_url: str


class SessionResponse(BaseModel):
    """Full client-facing view of a CV Builder & Optimizer session."""

    session_id: str
    path: SessionPath
    status: SessionStatus
    question_count: int = 0
    max_questions: int = 12
    weak_match: bool = False
    honest_fit_note: str = ""
    warnings: list[str] = Field(default_factory=list)
    job_profile: JobProfile | None = None
    candidate_profile: CandidateProfile | None = None
    gap_analysis: GapAnalysis | None = None
    messages: list[InterviewMessage] = Field(default_factory=list)
    cv_draft: CVDraft | None = None
    fact_check_history: list[FactCheckReport] = Field(default_factory=list)
    ats_before: ATSReport | None = None
    ats_after: ATSReport | None = None
    visual_diff: list[DiffLine] = Field(default_factory=list)
    activity_log: list[AgentActivityEvent] = Field(default_factory=list)
    files: list[FileInfo] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
