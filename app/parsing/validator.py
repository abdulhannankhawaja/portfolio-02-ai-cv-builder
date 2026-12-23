"""Upload validation: extension allow-list, size limits, and magic-byte sniffing.

Never trust a file's extension or HTTP Content-Type header alone.
"""

from __future__ import annotations

import zipfile
from io import BytesIO
from pathlib import Path

from app.config import ALLOWED_CV_EXTENSIONS, ALLOWED_JD_EXTENSIONS, get_settings
from app.guardrails import GuardrailError


def validate_upload_metadata(
    filename: str,
    content: bytes,
    purpose: str = "cv",
) -> str:
    """Validate file size, extension, and binary magic bytes.

    Returns normalized extension without leading dot (`"pdf"`, `"docx"`, `"txt"`, `"md"`).
    Raises `GuardrailError` with HTTP `413` (too large), `415` (unsupported/spoofed),
    or `400` (empty file).
    """
    settings = get_settings()
    allowed = ALLOWED_CV_EXTENSIONS if purpose == "cv" else ALLOWED_JD_EXTENSIONS

    if not filename:
        raise GuardrailError(
            error_code="MISSING_FILENAME",
            message="Uploaded file must include a filename.",
            http_status=400,
            rule="missing_filename",
        )

    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise GuardrailError(
            error_code="UNSUPPORTED_FILE_TYPE",
            message=(
                f"Unsupported file type '{ext or 'unknown'}'. "
                f"Allowed formats: {', '.join(sorted(allowed))}."
            ),
            http_status=415,
            rule="extension_allowlist",
            details={"extension": ext},
        )

    if not content:
        raise GuardrailError(
            error_code="EMPTY_FILE",
            message="Uploaded file is empty.",
            http_status=400,
            rule="empty_file",
        )

    if len(content) > settings.max_upload_size_bytes:
        raise GuardrailError(
            error_code="FILE_TOO_LARGE",
            message=(
                f"File exceeds the {settings.max_upload_size_mb} MB limit "
                f"(received {len(content) / (1024 * 1024):.2f} MB)."
            ),
            http_status=413,
            rule="max_upload_size",
            details={"size_bytes": len(content), "limit_bytes": settings.max_upload_size_bytes},
        )

    # Magic-byte verification prevents spoofed executables/images renamed to .pdf/.docx.
    if ext == ".pdf":
        if not content[:1024].lstrip().startswith(b"%PDF-"):
            raise GuardrailError(
                error_code="INVALID_PDF_SIGNATURE",
                message="File extension is .pdf, but file contents are not a valid PDF.",
                http_status=415,
                rule="magic_bytes_pdf",
            )
    elif ext == ".docx":
        if not content.startswith(b"PK\x03\x04"):
            raise GuardrailError(
                error_code="INVALID_DOCX_SIGNATURE",
                message="File extension is .docx, but file contents are not a valid DOCX archive.",
                http_status=415,
                rule="magic_bytes_docx",
            )
        try:
            with zipfile.ZipFile(BytesIO(content)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise GuardrailError(
                        error_code="INVALID_DOCX_STRUCTURE",
                        message="Archive does not contain a valid Word document (word/document.xml).",
                        http_status=415,
                        rule="docx_structure",
                    )
        except zipfile.BadZipFile as exc:
            raise GuardrailError(
                error_code="CORRUPT_DOCX",
                message="Uploaded DOCX file is corrupted or unreadable.",
                http_status=400,
                rule="docx_corrupt",
            ) from exc
    elif ext in {".txt", ".md"}:
        if b"\x00" in content[:4096]:
            raise GuardrailError(
                error_code="BINARY_AS_TEXT",
                message="Text/Markdown upload appears to contain binary data.",
                http_status=415,
                rule="magic_bytes_text",
            )

    return ext.lstrip(".")
