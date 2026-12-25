"""Column-aware PDF parser with hidden prompt-injection span detection.

Uses PyMuPDF (`fitz`) to:
  1. Enforce page count limits.
  2. Inspect every text span for hidden/near-white text (not on a dark background),
     microscopic fonts (<4.5 pt), or off-page coordinates often used to hide
     prompt injections inside uploaded CVs.
  3. Detect two-column layouts and reorder blocks left-column then right-column
     so ATS/CV text stays coherent.
  4. Reject scanned/image-only PDFs with no extractable text (HTTP 400).
"""

from __future__ import annotations

import pymupdf as fitz  # PyMuPDF

from app.config import get_settings
from app.guardrails import GuardrailError, redact_pii
from app.schemas import HiddenSpanFinding, ParsedDocument


def _is_light_color(rgb_int: int) -> bool:
    """Return True if a 24-bit RGB integer represents white or near-white text."""
    r = (rgb_int >> 16) & 0xFF
    g = (rgb_int >> 8) & 0xFF
    b = rgb_int & 0xFF
    return r >= 230 and g >= 230 and b >= 230


def _is_dark_fill(fill: tuple[float, ...] | None) -> bool:
    """Return True if a PyMuPDF drawing fill tuple (0..1 RGB) is dark enough for white text."""
    if not fill or len(fill) < 3:
        return False
    luminance = 0.2126 * fill[0] + 0.7152 * fill[1] + 0.0722 * fill[2]
    return luminance < 0.65


def _bbox_overlaps_any(bbox: tuple[float, float, float, float], rects: list[fitz.Rect]) -> bool:
    """Check whether a text span center sits inside any dark background rectangle."""
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    pt = fitz.Point(cx, cy)
    return any(rect.contains(pt) for rect in rects)


def _is_off_page(bbox: tuple[float, float, float, float], page_rect: fitz.Rect) -> bool:
    """Return True when text is positioned outside the visible page bounds."""
    margin = 4.0
    return (
        bbox[2] < -margin
        or bbox[3] < -margin
        or bbox[0] > page_rect.width + margin
        or bbox[1] > page_rect.height + margin
    )


def _order_blocks_column_aware(
    blocks: list[tuple[float, float, float, float, str]],
    page_width: float,
) -> tuple[list[str], bool]:
    """Order blocks naturally, handling standard two-column CV layouts.

    Full-width blocks (>=58% page width) stay anchored chronologically; narrow
    blocks split into left vs right columns and are emitted left-then-right when
    vertical overlap confirms a real two-column layout.
    """
    if len(blocks) < 4:
        return [b[4] for b in sorted(blocks, key=lambda x: (round(x[1], 1), x[0]))], False

    mid_x = page_width * 0.48
    wide: list[tuple[float, float, float, float, str]] = []
    left: list[tuple[float, float, float, float, str]] = []
    right: list[tuple[float, float, float, float, str]] = []

    for blk in blocks:
        x0, y0, x1, y1, _ = blk
        width = x1 - x0
        if width >= page_width * 0.58:
            wide.append(blk)
        elif x0 < mid_x and (x0 + x1) / 2.0 < page_width * 0.56:
            left.append(blk)
        else:
            right.append(blk)

    if len(left) >= 2 and len(right) >= 2:
        # Confirm vertical overlap exists between the two columns (not just indented lines).
        left_y_min, left_y_max = min(b[1] for b in left), max(b[3] for b in left)
        right_y_min, right_y_max = min(b[1] for b in right), max(b[3] for b in right)
        overlap = min(left_y_max, right_y_max) - max(left_y_min, right_y_min)
        if overlap > 40:
            col_top = min(left_y_min, right_y_min)
            top_wide = sorted([b for b in wide if b[1] < col_top], key=lambda x: (x[1], x[0]))
            mid_wide = sorted([b for b in wide if col_top <= b[1] <= max(left_y_max, right_y_max)], key=lambda x: (x[1], x[0]))
            bot_wide = sorted([b for b in wide if b[1] > max(left_y_max, right_y_max)], key=lambda x: (x[1], x[0]))
            ordered = (
                [b[4] for b in top_wide]
                + [b[4] for b in sorted(left, key=lambda x: (x[1], x[0]))]
                + [b[4] for b in sorted(right, key=lambda x: (x[1], x[0]))]
                + [b[4] for b in mid_wide]
                + [b[4] for b in bot_wide]
            )
            return ordered, True

    return [b[4] for b in sorted(blocks, key=lambda x: (round(x[1] / 6) * 6, x[0]))], False


def parse_pdf(content: bytes, purpose: str = "cv") -> ParsedDocument:
    """Extract clean, column-ordered text from a PDF and flag hidden spans."""
    settings = get_settings()

    try:
        doc = fitz.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise GuardrailError(
            error_code="CORRUPT_PDF",
            message="Uploaded PDF file could not be opened or is corrupted.",
            http_status=400,
            rule="pdf_open",
        ) from exc

    with doc:
        page_count = doc.page_count
        if page_count == 0:
            raise GuardrailError(
                error_code="EMPTY_PDF",
                message="Uploaded PDF contains no pages.",
                http_status=400,
                rule="pdf_empty",
            )
        if page_count > settings.max_pdf_pages:
            raise GuardrailError(
                error_code="PDF_TOO_MANY_PAGES",
                message=(
                    f"PDF has {page_count} pages, exceeding the {settings.max_pdf_pages}-page limit."
                ),
                http_status=413,
                rule="max_pdf_pages",
                details={"page_count": page_count, "limit": settings.max_pdf_pages},
            )

        page_texts: list[str] = []
        hidden_findings: list[HiddenSpanFinding] = []
        two_column_any = False

        for page_idx, page in enumerate(doc, start=1):
            rect = page.rect
            # Collect dark background shapes so white text on navy sidebars is NOT misflagged.
            dark_rects: list[fitz.Rect] = []
            try:
                for drawing in page.get_drawings():
                    if _is_dark_fill(drawing.get("fill")) and drawing.get("rect"):
                        dark_rects.append(drawing["rect"])
            except Exception:
                dark_rects = []

            raw_dict = page.get_text("dict")
            visible_blocks: list[tuple[float, float, float, float, str]] = []

            for block in raw_dict.get("blocks", []):
                if block.get("type") != 0:  # text blocks only (skip images)
                    continue
                kept_lines: list[str] = []
                for line in block.get("lines", []):
                    kept_spans: list[str] = []
                    for span in line.get("spans", []):
                        txt = span.get("text", "")
                        if not txt or not txt.strip():
                            continue
                        bbox = tuple(span.get("bbox", (0, 0, 0, 0)))
                        size = float(span.get("size", 10.0))
                        color = int(span.get("color", 0))

                        reason = ""
                        if _is_off_page(bbox, rect):
                            reason = "off_page_text"
                        elif size < 4.5 and len(txt.strip()) >= 8:
                            reason = f"tiny_font_{size:.1f}pt"
                        elif _is_light_color(color) and not _bbox_overlaps_any(bbox, dark_rects):
                            reason = "near_white_hidden_text"

                        if reason:
                            hidden_findings.append(
                                HiddenSpanFinding(
                                    page=page_idx,
                                    reason=reason,
                                    preview_redacted=redact_pii(txt.strip())[:140],
                                )
                            )
                            continue  # Quarantine hidden spans from visible CV text.

                        kept_spans.append(txt)
                    line_txt = " ".join(s.strip() for s in kept_spans if s.strip())
                    if line_txt:
                        kept_lines.append(line_txt)

                block_txt = "\n".join(kept_lines).strip()
                if block_txt:
                    x0, y0, x1, y1 = block.get("bbox", (0.0, 0.0, rect.width, 0.0))
                    visible_blocks.append((x0, y0, x1, y1, block_txt))

            ordered_blocks, is_two_col = _order_blocks_column_aware(visible_blocks, rect.width)
            if is_two_col:
                two_column_any = True
            if ordered_blocks:
                page_texts.append("\n\n".join(ordered_blocks))

    full_text = "\n\n".join(page_texts).strip()
    min_chars = settings.min_cv_text_chars if purpose == "cv" else settings.min_jd_chars
    if len(full_text) < min_chars:
        raise GuardrailError(
            error_code="NO_EXTRACTABLE_TEXT",
            message=(
                "No extractable text was found in this PDF. It appears to be scanned or "
                "image-only. Please upload a text-selectable PDF, DOCX, TXT, or MD file."
            ),
            http_status=400,
            rule="scanned_pdf",
            details={"extracted_chars": len(full_text), "min_required": min_chars},
        )

    warnings: list[str] = []
    if two_column_any:
        warnings.append("Two-column layout detected; text was reordered left-column then right-column.")
    if page_count >= 5 and purpose == "cv":
        warnings.append(f"Long CV ({page_count} pages) detected; output will be condensed to 1-2 pages.")
    if hidden_findings:
        warnings.append(
            f"Quarantined {len(hidden_findings)} hidden/suspicious text span(s) inside the PDF."
        )

    return ParsedDocument(
        file_format="pdf",
        text=full_text,
        page_count=page_count,
        char_count=len(full_text),
        two_column_detected=two_column_any,
        hidden_text_detected=bool(hidden_findings),
        hidden_findings=hidden_findings,
        layout_warnings=warnings,
    )
