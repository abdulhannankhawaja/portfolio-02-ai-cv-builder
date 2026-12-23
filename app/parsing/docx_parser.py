"""DOCX parser preserving reading order across paragraphs and tables.

Also inspects XML run properties (`w:vanish`, near-white `w:color`, tiny `w:sz`)
to quarantine hidden prompt-injection text embedded inside Word documents.
"""

from __future__ import annotations

from io import BytesIO

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.config import get_settings
from app.guardrails import GuardrailError, redact_pii
from app.schemas import HiddenSpanFinding, ParsedDocument


def _is_hidden_run(run_xml) -> str:
    """Inspect a DOCX XML `<w:r>` element for hidden/vanished/white/tiny text."""
    rpr = run_xml.find(qn("w:rPr"))
    if rpr is None:
        return ""
    if rpr.find(qn("w:vanish")) is not None:
        return "docx_vanish_text"
    color_el = rpr.find(qn("w:color"))
    if color_el is not None:
        val = (color_el.get(qn("w:val")) or "").upper()
        if len(val) == 6:
            try:
                r, g, b = int(val[0:2], 16), int(val[2:4], 16), int(val[4:6], 16)
                if r >= 230 and g >= 230 and b >= 230:
                    return "docx_near_white_text"
            except ValueError:
                pass
    sz_el = rpr.find(qn("w:sz"))
    if sz_el is not None:
        try:
            # w:sz is stored in half-points (9 == 4.5pt).
            if int(sz_el.get(qn("w:val")) or 20) < 9:
                return "docx_tiny_font"
        except ValueError:
            pass
    return ""


def _extract_paragraph_text(
    paragraph: Paragraph,
    hidden_findings: list[HiddenSpanFinding],
) -> str:
    """Return visible paragraph text while quarantining hidden runs."""
    visible_parts: list[str] = []
    for run in paragraph.runs:
        text = run.text or ""
        if not text.strip():
            visible_parts.append(text)
            continue
        reason = _is_hidden_run(run._r)
        if reason:
            hidden_findings.append(
                HiddenSpanFinding(
                    page=1,
                    reason=reason,
                    preview_redacted=redact_pii(text.strip())[:140],
                )
            )
            continue
        visible_parts.append(text)
    return "".join(visible_parts).strip()


def _extract_table_lines(
    table: Table,
    hidden_findings: list[HiddenSpanFinding],
) -> list[str]:
    """Extract DOCX table rows cleanly, skipping duplicate merged-cell references."""
    lines: list[str] = []
    for row in table.rows:
        seen_tcs: set[int] = set()
        cells_text: list[str] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tcs:
                continue
            seen_tcs.add(tc_id)
            para_texts = [
                _extract_paragraph_text(p, hidden_findings)
                for p in cell.paragraphs
            ]
            # Handle nested tables recursively if present.
            for nested in cell.tables:
                para_texts.extend(_extract_table_lines(nested, hidden_findings))
            joined = " | ".join(t for t in para_texts if t)
            if joined:
                cells_text.append(joined)
        if cells_text:
            lines.append(" | ".join(cells_text))
    return lines


def parse_docx(content: bytes, purpose: str = "cv") -> ParsedDocument:
    """Extract text from a DOCX file in exact body order (paragraphs + tables)."""
    settings = get_settings()
    try:
        doc = Document(BytesIO(content))
    except Exception as exc:
        raise GuardrailError(
            error_code="CORRUPT_DOCX",
            message="Uploaded DOCX file could not be opened or is corrupted.",
            http_status=400,
            rule="docx_open",
        ) from exc

    hidden_findings: list[HiddenSpanFinding] = []
    chunks: list[str] = []
    tables_count = 0

    # Extract header text first (many CVs put name & contact info in the document header).
    for section in doc.sections:
        for hp in section.header.paragraphs:
            txt = _extract_paragraph_text(hp, hidden_findings)
            if txt and txt not in chunks:
                chunks.append(txt)

    # Walk body children in visual order so interleaved tables keep section context.
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            para = Paragraph(child, doc)
            txt = _extract_paragraph_text(para, hidden_findings)
            if txt:
                chunks.append(txt)
        elif child.tag == qn("w:tbl"):
            tables_count += 1
            table = Table(child, doc)
            chunks.extend(_extract_table_lines(table, hidden_findings))

    full_text = "\n".join(chunks).strip()
    min_chars = settings.min_cv_text_chars if purpose == "cv" else settings.min_jd_chars
    if len(full_text) < min_chars:
        raise GuardrailError(
            error_code="NO_EXTRACTABLE_TEXT",
            message="Uploaded DOCX contains too little extractable text.",
            http_status=400,
            rule="empty_docx",
            details={"extracted_chars": len(full_text), "min_required": min_chars},
        )

    warnings: list[str] = []
    if tables_count:
        warnings.append(
            f"Extracted {tables_count} table(s) from DOCX; output will use ATS-friendly single-column format."
        )
    if hidden_findings:
        warnings.append(
            f"Quarantined {len(hidden_findings)} hidden/suspicious run(s) inside the DOCX."
        )

    # Estimate page count roughly (~3000 chars/page) since DOCX has no fixed page tree.
    est_pages = max(1, (len(full_text) + 2999) // 3000)

    return ParsedDocument(
        file_format="docx",
        text=full_text,
        page_count=est_pages,
        char_count=len(full_text),
        tables_extracted=tables_count,
        hidden_text_detected=bool(hidden_findings),
        hidden_findings=hidden_findings,
        layout_warnings=warnings,
    )
