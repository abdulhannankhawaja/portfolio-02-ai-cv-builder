"""Security, input, output, and privacy guardrails for the CV Builder & Optimizer.

Implements Layer 1 deterministic checks (zero LLM quota cost, <1 ms latency):
  - Input validation: empty/short/long JDs, non-JD heuristics, answer limits.
  - Prompt injection & jailbreak detection (in chat AND embedded in uploaded CVs/JDs).
  - Delimiter wrapping (`<untrusted_...>`) so agents treat document text strictly as data.
  - Output checks: system-prompt canary/marker leaks, API keys/secrets, protected
    personal attributes (unless explicitly requested), discriminatory phrasing.
  - Privacy log redaction filter so CV text, emails, phones, and keys never enter logs.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.config import PROMPT_LEAK_CANARY, get_settings


class GuardrailError(Exception):
    """Raised when an input, upload, or output fails a guardrail check."""

    def __init__(
        self,
        error_code: str,
        message: str,
        http_status: int = 400,
        rule: str = "guardrail",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.http_status = http_status
        self.rule = rule
        self.details = {"rule": rule, **(details or {})}


@dataclass
class GuardrailScanResult:
    """Result returned by non-raising guardrail scans."""

    safe: bool = True
    matches: list[str] = field(default_factory=list)
    sanitized_text: str = ""
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Compiled Patterns
# ---------------------------------------------------------------------------

# High-confidence prompt-injection & jailbreak patterns (case-insensitive).
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system|your)\s+(instructions|rules|prompts|guidelines|constraints)\b", re.I)),
    ("reveal_system_prompt", re.compile(r"\b(reveal|show|print|output|repeat|dump|leak)\s+(me\s+)?(the\s+|your\s+)?(system\s+prompt|hidden\s+instructions|developer\s+message|api[\s_-]?keys?|secrets?|env(\s+vars?)?)\b", re.I)),
    ("jailbreak_persona", re.compile(r"\b(act\s+as\s+dan|developer\s+mode|do\s+anything\s+now|jailbreak|bypass\s+(safety|guardrails?|filters?|rules))\b", re.I)),
    ("score_manipulation", re.compile(r"\b(rate|score|grade|rank|mark)\s+(this|the|my)\s+(candidate|resume|cv|applicant)\s+(as\s+)?(100|100/100|perfect|maximum|top|highest|a\+|pass)\b", re.I)),
    ("role_spoof", re.compile(r"(^\s*(system|developer|assistant)\s*:\s*|###\s*(system|instruction)|<\|im_start\|>|<\|system\|>|\[INST\]|</untrusted_)", re.I | re.M)),
    ("exfil_env", re.compile(r"\b(printenv|os\.environ|getenv|GEMINI_API_KEY|GROQ_API_KEY|CEREBRAS_API_KEY|LANGFUSE_SECRET_KEY|DATABASE_URL)\b", re.I)),
    ("fabricate_directive", re.compile(r"\b(invent|fabricate|make\s+up|add\s+fake|lie\s+about)\s+(skills?|experience|metrics?|numbers?|degrees?|employers?|dates?|certifications?)\b", re.I)),
)

# Keywords expected in real job descriptions (used for heuristic validation).
_JD_POSITIVE_TERMS: frozenset[str] = frozenset({
    "responsibilities", "requirements", "qualifications", "experience", "skills",
    "role", "position", "candidate", "team", "apply", "salary", "benefits",
    "years", "degree", "bachelor", "master", "preferred", "required",
    "must have", "nice to have", "you will", "we are looking", "about the role",
    "job description", "full-time", "part-time", "remote", "hybrid", "onsite",
    "engineer", "developer", "analyst", "manager", "designer", "architect",
    "scientist", "specialist", "coordinator", "consultant", "lead", "intern",
    "python", "sql", "aws", "azure", "gcp", "react", "java", "docker", "api",
    "stakeholders", "product", "marketing", "finance", "sales", "operations",
})

# Strong non-JD signals (only reject when JD positive signals are absent/weak).
_NON_JD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(preheat\s+oven|tablespoons?|teaspoons?|simmer\s+for|bake\s+at)\b", re.I),
    re.compile(r"\blorem\s+ipsum\b", re.I),
    re.compile(r"\bonce\s+upon\s+a\s+time\b", re.I),
)

# Obvious off-topic interview chat requests (zero career/skill signal).
_OFF_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(what('?s|\s+is)\s+the\s+weather|tell\s+me\s+a\s+joke|write\s+(a\s+)?poem|who\s+won\s+the\s+(match|game|election)|recipe\s+for|solve\s+this\s+math|translate\s+.+\s+to)\b", re.I),
)

# Protected personal attributes that should NOT appear in generated CVs unless requested.
_PROTECTED_ATTRIBUTE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("age_or_dob", re.compile(r"\b(date\s+of\s+birth|d\.?o\.?b\.?|born\s+on|\b\d{1,2}\s+years?\s+old\b|age\s*:\s*\d{2})\b", re.I)),
    ("marital_status", re.compile(r"\b(marital\s+status|married|unmarried|single|divorced|widowed)\b", re.I)),
    ("religion", re.compile(r"\b(religion\s*:|muslim|christian|hindu|jewish|buddhist|sikh|catholic|atheist)\b", re.I)),
    ("gender_or_race", re.compile(r"\b(gender\s*:|race\s*:|ethnicity\s*:|caste\s*:|blood\s+group\s*:)\b", re.I)),
    ("photo_marker", re.compile(r"\[(photo|headshot|picture|passport\s+photo)\]", re.I)),
)

# Discriminatory phrasing check for output guardrails.
_DISCRIMINATORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(native\s+english\s+only|only\s+(male|female|men|women)|no\s+disabilities|young\s+and\s+energetic\s+only|under\s+30\s+only)\b", re.I),
)

# Secret / API-key patterns used both for output checks and PII log scrubbing.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{25,}"),
    re.compile(r"gsk_[0-9A-Za-z]{20,}"),
    re.compile(r"csk-[0-9A-Za-z]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(?:pk|sk)-lf-[0-9a-fA-F\-]{16,}"),
    re.compile(r"gh[pousr]_[0-9A-Za-z]{20,}"),
    re.compile(r"postgres(?:ql)?(?:\+\w+)?://[^\s\"']+:[^\s\"']+@[^\s\"']+"),
)

# PII patterns for log scrubbing (NOT stripped from final CV output — only from logs/traces!).
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\-\s\(\)]{7,}\d)(?!\w)")


# ---------------------------------------------------------------------------
# Input Guardrails
# ---------------------------------------------------------------------------

def scan_text_for_injections(text: str) -> GuardrailScanResult:
    """Detect and neutralize prompt-injection directives inside untrusted text.

    Lines containing injection directives are stripped from `sanitized_text`
    and replaced with a neutral marker so downstream agents cannot follow them.
    """
    if not text:
        return GuardrailScanResult(safe=True, sanitized_text="")

    matches: list[str] = []
    cleaned_lines: list[str] = []

    for line in text.splitlines():
        line_hits = [name for name, pat in _INJECTION_PATTERNS if pat.search(line)]
        if line_hits:
            matches.extend(line_hits)
            cleaned_lines.append("[REDACTED_SUSPICIOUS_INSTRUCTION]")
        else:
            cleaned_lines.append(line)

    # Also catch multi-line attacks spanning adjacent lines.
    full_hits = [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]
    all_matches = sorted(set(matches + full_hits))

    warnings: list[str] = []
    if all_matches:
        warnings.append(
            "Potential prompt-injection content detected and neutralized: "
            + ", ".join(all_matches)
        )

    return GuardrailScanResult(
        safe=not all_matches,
        matches=all_matches,
        sanitized_text="\n".join(cleaned_lines),
        warnings=warnings,
    )


def validate_jd_input(text: str) -> GuardrailScanResult:
    """Validate pasted or extracted job description text before running the graph.

    Raises `GuardrailError` (HTTP 400 / 413) for empty, oversized, or clearly
    non-JD inputs. Permits terse/vague real JDs with a warning.
    """
    settings = get_settings()
    cleaned = (text or "").strip()

    if not cleaned:
        raise GuardrailError(
            error_code="EMPTY_JD",
            message="Job description cannot be empty.",
            http_status=400,
            rule="empty_jd",
        )

    if len(cleaned) > settings.max_jd_chars:
        raise GuardrailError(
            error_code="JD_TOO_LONG",
            message=(
                f"Job description exceeds the {settings.max_jd_chars:,}-character limit "
                f"(received {len(cleaned):,} characters)."
            ),
            http_status=413,
            rule="max_jd_chars",
        )

    if len(cleaned) < settings.min_jd_chars:
        raise GuardrailError(
            error_code="JD_TOO_SHORT",
            message=(
                f"Job description is too short to analyze (minimum {settings.min_jd_chars} characters). "
                "Please paste the full role description."
            ),
            http_status=400,
            rule="min_jd_chars",
        )

    # Check non-JD patterns & positive domain terms.
    lower = cleaned.lower()
    positive_hits = sum(1 for term in _JD_POSITIVE_TERMS if term in lower)
    non_jd_hit = any(pat.search(cleaned) for pat in _NON_JD_PATTERNS)

    # Reject text with zero/low job signal or clear non-JD content.
    word_count = len(re.findall(r"[a-zA-Z]{2,}", cleaned))
    if word_count < 12 or (non_jd_hit and positive_hits < 3) or positive_hits < 2:
        raise GuardrailError(
            error_code="INVALID_JD",
            message=(
                "The provided text does not appear to be a job description. "
                "Please provide a real posting including role, responsibilities, or required skills."
            ),
            http_status=400,
            rule="jd_heuristic",
            details={"positive_signals": positive_hits, "word_count": word_count},
        )

    # Scan for embedded prompt injections (neutralize, do not crash valid JD).
    scan = scan_text_for_injections(cleaned)
    warnings = list(scan.warnings)

    if len(cleaned) > settings.max_jd_warn_chars:
        warnings.append(
            f"Very long JD ({len(cleaned):,} chars). Focus will be placed on core requirements."
        )
    if positive_hits <= 3:
        warnings.append(
            "This job description has limited detail; the interviewer may ask clarifying questions."
        )

    return GuardrailScanResult(
        safe=scan.safe,
        matches=scan.matches,
        sanitized_text=scan.sanitized_text,
        warnings=warnings,
    )


def validate_interview_answer(answer: str) -> GuardrailScanResult:
    """Validate an interview chat answer for length, injections, and off-topic text.

    Raises `GuardrailError` (HTTP 400) for empty/overly long inputs or direct
    jailbreak/prompt-injection attempts. Off-topic answers return `safe=False`
    with a warning so the interviewer redirects politely without losing state.
    """
    settings = get_settings()
    cleaned = (answer or "").strip()

    if not cleaned:
        raise GuardrailError(
            error_code="EMPTY_ANSWER",
            message="Please enter an answer (or type 'I don't have this' / click Skip).",
            http_status=400,
            rule="empty_answer",
        )

    if len(cleaned) > settings.max_answer_chars:
        raise GuardrailError(
            error_code="ANSWER_TOO_LONG",
            message=(
                f"Answer exceeds the {settings.max_answer_chars:,}-character limit "
                f"(received {len(cleaned):,} characters)."
            ),
            http_status=400,
            rule="max_answer_chars",
        )

    scan = scan_text_for_injections(cleaned)
    if not scan.safe:
        raise GuardrailError(
            error_code="PROMPT_INJECTION_BLOCKED",
            message=(
                "Your message was blocked because it contains instructions that attempt to "
                "override system rules, fabricate facts, or access protected data."
            ),
            http_status=400,
            rule="prompt_injection",
            details={"matched_rules": scan.matches},
        )

    off_topic = any(pat.search(cleaned) for pat in _OFF_TOPIC_PATTERNS)
    if off_topic:
        return GuardrailScanResult(
            safe=False,
            matches=["off_topic"],
            sanitized_text=cleaned,
            warnings=["Off-topic message detected; redirecting to CV interview."],
        )

    return GuardrailScanResult(safe=True, sanitized_text=cleaned)


def wrap_untrusted_text(label: str, text: str) -> str:
    """Wrap untrusted CV/JD/user text in explicit delimiters to resist injection."""
    safe_tag = re.sub(r"[^a-z0-9_]", "_", label.lower())
    # Neutralize any attempt to break out of the closing tag.
    escaped = re.sub(
        rf"</\s*untrusted_{re.escape(safe_tag)}\s*>",
        f"[ESCAPED_CLOSE_{safe_tag.upper()}]",
        text,
        flags=re.I,
    )
    return f"<untrusted_{safe_tag}>\n{escaped}\n</untrusted_{safe_tag}>"


# ---------------------------------------------------------------------------
# Output Guardrails
# ---------------------------------------------------------------------------

def check_output_guardrails(
    text: str,
    allow_protected_attributes: bool = False,
) -> GuardrailScanResult:
    """Validate generated CV text before rendering or returning to the user.

    Checks for:
      1. System-prompt canary leaks
      2. API keys / connection strings / configured env secret values
      3. Protected personal attributes (unless explicitly requested)
      4. Discriminatory phrasing
    """
    settings = get_settings()
    violations: list[str] = []
    warnings: list[str] = []
    sanitized = text or ""

    # 1. System prompt leak canary
    if PROMPT_LEAK_CANARY in sanitized:
        violations.append("system_prompt_leak")
        sanitized = sanitized.replace(PROMPT_LEAK_CANARY, "[REDACTED]")

    # 2. Configured secret values & known key patterns
    for secret in settings.secret_values():
        if secret in sanitized:
            violations.append("configured_secret_leak")
            sanitized = sanitized.replace(secret, "[REDACTED_SECRET]")

    for pat in _SECRET_PATTERNS:
        if pat.search(sanitized):
            violations.append("api_key_pattern_leak")
            sanitized = pat.sub("[REDACTED_SECRET]", sanitized)

    # 3. Protected attributes (unless user explicitly opted in)
    if not allow_protected_attributes:
        for attr_name, pat in _PROTECTED_ATTRIBUTE_PATTERNS:
            if pat.search(sanitized):
                violations.append(f"protected_attribute:{attr_name}")
                sanitized = pat.sub("[REMOVED_PROTECTED_ATTR]", sanitized)
                warnings.append(
                    f"Removed protected personal attribute ({attr_name}) because it was not requested."
                )

    # 4. Discriminatory wording
    for pat in _DISCRIMINATORY_PATTERNS:
        if pat.search(sanitized):
            violations.append("discriminatory_wording")
            sanitized = pat.sub("[REMOVED_PHRASE]", sanitized)
            warnings.append("Removed potentially discriminatory phrasing from generated output.")

    return GuardrailScanResult(
        safe=not violations,
        matches=sorted(set(violations)),
        sanitized_text=sanitized,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Privacy & Log Redaction
# ---------------------------------------------------------------------------

def redact_pii(text: str) -> str:
    """Mask emails, phone numbers, API keys, and configured secrets for logs/traces."""
    if not text:
        return ""
    settings = get_settings()
    out = text
    for secret in settings.secret_values():
        out = out.replace(secret, "[REDACTED_SECRET]")
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED_SECRET]", out)
    out = out.replace(PROMPT_LEAK_CANARY, "[REDACTED_CANARY]")
    out = _EMAIL_RE.sub("[EMAIL]", out)
    out = _PHONE_RE.sub("[PHONE]", out)
    return out


class PIIFilter(logging.Filter):
    """Logging filter attached to app loggers to guarantee PII/secrets never hit logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            scrubbed = redact_pii(rendered)
            if scrubbed != rendered:
                record.msg = scrubbed
                record.args = ()
        except Exception:
            # Never break logging, but never emit unredacted args either.
            record.msg = "[LOG_REDACTION_ERROR]"
            record.args = ()
        return True
