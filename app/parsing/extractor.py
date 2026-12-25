"""Unified document extraction entry point with guardrails and section hints.

Routes PDF, DOCX, TXT, and MD uploads through magic-byte validation, format-specific
parsing, prompt-injection sanitization, and lightweight section-heading detection.
Never logs raw document content.
"""

from __future__ import annotations

import logging
import re

from app.guardrails import GuardrailError, scan_text_for_injections, validate_jd_input
from app.parsing.docx_parser import parse_docx
from app.parsing.pdf_parser import parse_pdf
from app.parsing.text_parser import parse_text_file
from app.parsing.validator import validate_upload_metadata
from app.schemas import ParsedDocument


logger = logging.getLogger(__name__)

# Common section headings tagged to help CVParserAgent preserve provenance.
_SECTION_HEADING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("summary", re.compile(r"^\s*(professional\s+)?(summary|profile|objective|about(\s+me)?)\s*:?\s*$", re.I | re.M)),
    ("experience", re.compile(r"^\s*(work\s+|professional\s+)?(experience|employment(\s+history)?|career\s+history)\s*:?\s*$", re.I | re.M)),
    ("education", re.compile(r"^\s*(education|academic(\s+background)?|qualifications)\s*:?\s*$", re.I | re.M)),
    ("skills", re.compile(r"^\s*(technical\s+|core\s+|key\s+)?skills(\s*&\s*tools)?\s*:?\s*$", re.I | re.M)),
    ("projects", re.compile(r"^\s*(key\s+|selected\s+|personal\s+|academic\s+)?projects\s*:?\s*$", re.I | re.M)),
    ("certifications", re.compile(r"^\s*(certifications?|licenses?(\s*&\s*certifications?)?|courses?)\s*:?\s*$", re.I | re.M)),
    ("languages", re.compile(r"^\s*languages\s*:?\s*$", re.I | re.M)),
)


def detect_section_hints(text: str) -> list[str]:
    """Return canonical section names spotted in extracted CV text."""
    return [name for name, pat in _SECTION_HEADING_PATTERNS if pat.search(text)]


def extract_document(
    filename: str,
    content: bytes,
    purpose: str = "cv",
) -> ParsedDocument:
    """Validate, parse, sanitize, and annotate an uploaded CV or JD file.

    Parameters
    ----------
    filename:
        Original upload filename (used only for extension check; not logged verbatim).
    content:
        Raw bytes of the uploaded file.
    purpose:
        `"cv"` or `"jd"` — controls validation rules (e.g. JD heuristic checks).
    """
    fmt = validate_upload_metadata(filename, content, purpose=purpose)

    if fmt == "pdf":
        doc = parse_pdf(content, purpose=purpose)
    elif fmt == "docx":
        doc = parse_docx(content, purpose=purpose)
    elif fmt in {"txt", "md"}:
        doc = parse_text_file(content, file_format=fmt, purpose=purpose)
    else:
        raise GuardrailError(
            error_code="UNSUPPORTED_FILE_TYPE",
            message=f"Unsupported file format: {fmt}",
            http_status=415,
            rule="dispatch_format",
        )

    # Scan visible extracted text (and hidden finding previews) for prompt injections.
    scan = scan_text_for_injections(doc.text)
    hidden_injection_hits: list[str] = []
    for finding in doc.hidden_findings:
        h_scan = scan_text_for_injections(finding.preview_redacted)
        hidden_injection_hits.extend(h_scan.matches)

    all_injections = sorted(set(scan.matches + hidden_injection_hits))
    doc.text = scan.sanitized_text
    doc.injection_detected = bool(all_injections)
    doc.injection_matches = all_injections
    doc.layout_warnings.extend(scan.warnings)

    if purpose == "jd":
        jd_check = validate_jd_input(doc.text)
        doc.text = jd_check.sanitized_text
        for w in jd_check.warnings:
            if w not in doc.layout_warnings:
                doc.layout_warnings.append(w)
    else:
        doc.section_hints = detect_section_hints(doc.text)

    doc.char_count = len(doc.text)

    # Privacy-safe structured log: metadata only, never CV text or filename PII.
    logger.info(
        "document_extracted purpose=%s format=%s pages=%d chars=%d two_col=%s tables=%d hidden=%s injection=%s",
        purpose,
        doc.file_format,
        doc.page_count,
        doc.char_count,
        doc.two_column_detected,
        doc.tables_extracted,
        doc.hidden_text_detected,
        doc.injection_detected,
    )
    return doc
