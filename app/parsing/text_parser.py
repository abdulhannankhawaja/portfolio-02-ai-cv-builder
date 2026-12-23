"""Plain-text and Markdown document parser (Bonus B5 extra input sources)."""

from __future__ import annotations

from typing import Literal

from app.config import get_settings
from app.guardrails import GuardrailError
from app.schemas import ParsedDocument


def parse_text_file(
    content: bytes,
    file_format: Literal["txt", "md"],
    purpose: str = "cv",
) -> ParsedDocument:
    """Decode TXT or Markdown bytes cleanly and verify minimum extractable text."""
    settings = get_settings()
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = content.decode("latin-1", errors="replace")

    text = decoded.replace("\r\n", "\n").replace("\r", "\n").strip()
    min_chars = settings.min_cv_text_chars if purpose == "cv" else settings.min_jd_chars
    if len(text) < min_chars:
        raise GuardrailError(
            error_code="NO_EXTRACTABLE_TEXT",
            message="Uploaded text file contains too little content to process.",
            http_status=400,
            rule="empty_text_file",
            details={"extracted_chars": len(text), "min_required": min_chars},
        )

    est_pages = max(1, (len(text) + 2999) // 3000)
    return ParsedDocument(
        file_format=file_format,
        text=text,
        page_count=est_pages,
        char_count=len(text),
    )
