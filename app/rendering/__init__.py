"""ATS-friendly PDF (ReportLab) and editable DOCX (python-docx) renderers.

Both formats consume the exact same `CVDraft` object so content is guaranteed
identical across PDF and DOCX, using single-column layouts with standard
section headings, zero tables for layout, zero text boxes, and zero images.
"""

from app.rendering.docx_renderer import render_cv_docx
from app.rendering.pdf_renderer import render_cv_pdf

__all__ = ["render_cv_pdf", "render_cv_docx"]
