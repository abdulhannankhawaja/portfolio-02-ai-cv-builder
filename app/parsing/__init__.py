"""Document parsing layer for CVs and job descriptions.

Supports PDF (two-column aware + hidden white-text/tiny-font scan),
DOCX (paragraphs + tables in visual order + hidden run scan),
and TXT / MD (Bonus B5), with magic-byte validation and scanned-PDF rejection.
"""

from app.parsing.extractor import extract_document

__all__ = ["extract_document"]
