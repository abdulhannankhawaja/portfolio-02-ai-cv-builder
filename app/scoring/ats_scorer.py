"""Deterministic ATS scoring engine (0-100) for fair before/after comparison.

Why deterministic code instead of an LLM?
  - 100% repeatable, zero LLM token cost, zero variance between `ats_before`
    and `ats_after` on Path B, and transparent to audit in `DESIGN.md` & `EVAL.md`.

Scoring Breakdown (100 points total):
  - Keyword coverage: 55 pts (must-have keywords 45 pts + nice-to-have 10 pts)
  - Section structure: 15 pts (Summary, Skills, Experience/Projects, Education)
  - Length & page fit: 10 pts (ideal CV word range: 250-850 words ≈ 1-2 pages)
  - ATS formatting:    10 pts (no protected-attr violations, no garbled/table bloat)
  - Clarity & dates:   10 pts (bullet action density, consistent year/date usage)
"""

from __future__ import annotations

import re

from app.guardrails import check_output_guardrails
from app.schemas import ATSReport, JobProfile


_SECTION_CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("summary", re.compile(r"\b(summary|profile|objective)\b", re.I)),
    ("skills", re.compile(r"\b(skills|technologies|technical\s+skills)\b", re.I)),
    ("experience", re.compile(r"\b(experience|employment|projects)\b", re.I)),
    ("education", re.compile(r"\b(education|academic|degree)\b", re.I)),
)

# Light synonym/alias map so fair phrasing matches truthful keywords accurately.
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "postgresql": ("postgres", "psql"),
    "javascript": ("js",),
    "typescript": ("ts",),
    "kubernetes": ("k8s",),
    "rest api": ("rest apis", "restful api", "restful apis"),
    "ci/cd": ("ci cd", "continuous integration", "github actions"),
    "machine learning": ("ml",),
    "natural language processing": ("nlp",),
    "amazon web services": ("aws",),
    "google cloud": ("gcp",),
}

_DATE_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_BULLET_LINE_RE = re.compile(r"^\s*[-*•]\s+\S+", re.M)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _keyword_present(keyword: str, normalized_text: str) -> bool:
    """Return True if keyword (or a safe canonical alias) appears as a whole phrase."""
    kw = _normalize(keyword)
    if not kw:
        return False
    candidates = [kw, *_SYNONYMS.get(kw, ())]
    for cand in candidates:
        pattern = r"(?<![a-z0-9])" + re.escape(cand) + r"(?![a-z0-9])"
        if re.search(pattern, normalized_text):
            return True
    return False


def score_cv_against_job(
    cv_text: str,
    job_profile: JobProfile,
    *,
    allow_protected_attributes: bool = False,
) -> ATSReport:
    """Compute a deterministic, reproducible 0-100 ATS score for `cv_text` vs `job_profile`."""
    norm = _normalize(cv_text)
    words = re.findall(r"[A-Za-z0-9+#.\-/]+", cv_text)
    word_count = len(words)

    must_haves = job_profile.must_have_skills or job_profile.ats_keywords
    nice_to_haves = job_profile.nice_to_have_skills

    matched_must: list[str] = []
    missing_must: list[str] = []
    for kw in must_haves:
        if _keyword_present(kw, norm):
            matched_must.append(kw)
        else:
            missing_must.append(kw)

    matched_nice = [kw for kw in nice_to_haves if _keyword_present(kw, norm)]
    missing_nice = [kw for kw in nice_to_haves if kw not in matched_nice]

    must_pct = (len(matched_must) / len(must_haves) * 100.0) if must_haves else 100.0
    nice_pct = (len(matched_nice) / len(nice_to_haves) * 100.0) if nice_to_haves else 100.0

    # 1. Keyword coverage (55 pts)
    must_pts = round(45.0 * (must_pct / 100.0))
    nice_pts = round(10.0 * (nice_pct / 100.0))
    keyword_score = min(55, must_pts + nice_pts)

    # 2. Section structure (15 pts)
    sections_found = [name for name, pat in _SECTION_CHECKS if pat.search(cv_text)]
    structure_score = min(15, round(15.0 * (len(sections_found) / len(_SECTION_CHECKS))))

    # 3. Length / page fit (10 pts; ~250-850 words ≈ 1-2 ATS pages)
    if 250 <= word_count <= 850:
        length_score = 10
    elif 150 <= word_count < 250 or 851 <= word_count <= 1150:
        length_score = 7
    elif 80 <= word_count < 150 or 1151 <= word_count <= 1600:
        length_score = 4
    else:
        length_score = 2 if word_count > 0 else 0

    # 4. Formatting & ATS safety (10 pts)
    formatting_score = 10
    out_check = check_output_guardrails(
        cv_text, allow_protected_attributes=allow_protected_attributes
    )
    if any(m.startswith("protected_attribute:") for m in out_check.matches):
        formatting_score -= 4
    if "|" in cv_text and cv_text.count("|") > 40:
        # Heavy pipe density typically indicates multi-column/table flattening artifacts.
        formatting_score -= 3
    formatting_score = max(0, formatting_score)

    # 5. Clarity & date consistency (10 pts)
    bullets = len(_BULLET_LINE_RE.findall(cv_text))
    dates_found = len(_DATE_YEAR_RE.findall(cv_text))
    clarity_score = 0
    if bullets >= 3:
        clarity_score += 6
    elif bullets >= 1:
        clarity_score += 3
    if dates_found >= 2:
        clarity_score += 4
    elif dates_found == 1:
        clarity_score += 2
    clarity_score = min(10, clarity_score)

    total = max(0, min(100, keyword_score + structure_score + length_score + formatting_score + clarity_score))

    recs: list[str] = []
    if missing_must:
        recs.append(
            "Missing must-have keywords (add ONLY if you truthfully have them): "
            + ", ".join(missing_must[:6])
        )
    if len(sections_found) < len(_SECTION_CHECKS):
        missing_secs = [name for name, _ in _SECTION_CHECKS if name not in sections_found]
        recs.append("Include standard ATS headings: " + ", ".join(missing_secs))
    if word_count > 950:
        recs.append("Consider condensing to stay cleanly within 1-2 pages.")
    elif word_count < 200:
        recs.append("CV is quite brief; add verified project or coursework details if available.")

    # Preserve order while deduplicating matched/missing keyword display lists.
    all_matched = list(dict.fromkeys([*matched_must, *matched_nice]))
    all_missing = list(dict.fromkeys([*missing_must, *missing_nice]))

    return ATSReport(
        total_score=total,
        keyword_coverage_score=keyword_score,
        structure_score=structure_score,
        length_score=length_score,
        formatting_score=formatting_score,
        clarity_score=clarity_score,
        must_have_coverage_pct=round(must_pct, 1),
        matched_keywords=all_matched,
        missing_keywords=all_missing,
        sections_found=sections_found,
        word_count=word_count,
        recommendations=recs,
    )
