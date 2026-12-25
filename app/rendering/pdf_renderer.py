"""ReportLab PDF renderer producing ATS-friendly, single-column selectable PDFs.

Two clean ATS templates (Bonus B4):
  - `classic`: Traditional Times-Roman serif hierarchy, charcoal accent rules.
  - `modern`:  Clean Helvetica sans-serif hierarchy, deep slate-blue accent rules.

Pure Python (no Cairo/Pango/WeasyPrint native dependencies), tiny Docker footprint,
and guaranteed selectable native PDF text streams.
"""

from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from app.schemas import CVDraft, TemplateName


def _theme_config(template: TemplateName) -> dict:
    if template == TemplateName.MODERN:
        return {
            "font": "Helvetica",
            "font_bold": "Helvetica-Bold",
            "font_italic": "Helvetica-Oblique",
            "accent": colors.HexColor("#1E3A8A"),
            "text": colors.HexColor("#111827"),
            "muted": colors.HexColor("#4B5563"),
            "margin": 0.6 * inch,
            "name_size": 19,
            "heading_size": 10.5,
            "body_size": 9.5,
        }
    return {
        "font": "Times-Roman",
        "font_bold": "Times-Bold",
        "font_italic": "Times-Italic",
        "accent": colors.HexColor("#1F2937"),
        "text": colors.HexColor("#111827"),
        "muted": colors.HexColor("#374151"),
        "margin": 0.65 * inch,
        "name_size": 20,
        "heading_size": 11,
        "body_size": 10,
    }


def _safe(text: str) -> str:
    return escape((text or "").strip())


def render_cv_pdf(draft: CVDraft, template: TemplateName = TemplateName.CLASSIC) -> bytes:
    """Render a `CVDraft` to single-column, selectable ATS-friendly PDF bytes."""
    cfg = _theme_config(template)
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=LETTER,
        leftMargin=cfg["margin"],
        rightMargin=cfg["margin"],
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"{draft.full_name or 'Candidate'} - CV",
    )

    styles = getSampleStyleSheet()
    name_style = ParagraphStyle(
        "CVName",
        parent=styles["Normal"],
        fontName=cfg["font_bold"],
        fontSize=cfg["name_size"],
        leading=cfg["name_size"] + 4,
        textColor=cfg["accent"],
        spaceAfter=2,
    )
    headline_style = ParagraphStyle(
        "CVHeadline",
        parent=styles["Normal"],
        fontName=cfg["font"],
        fontSize=cfg["body_size"] + 1,
        leading=cfg["body_size"] + 4,
        textColor=cfg["muted"],
        spaceAfter=2,
    )
    contact_style = ParagraphStyle(
        "CVContact",
        parent=styles["Normal"],
        fontName=cfg["font"],
        fontSize=cfg["body_size"] - 0.5,
        leading=cfg["body_size"] + 2.5,
        textColor=cfg["muted"],
        spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "CVHeading",
        parent=styles["Normal"],
        fontName=cfg["font_bold"],
        fontSize=cfg["heading_size"],
        leading=cfg["heading_size"] + 3,
        textColor=cfg["accent"],
        spaceBefore=9,
        spaceAfter=2,
        keepWithNext=True,
    )
    role_style = ParagraphStyle(
        "CVRole",
        parent=styles["Normal"],
        fontName=cfg["font_bold"],
        fontSize=cfg["body_size"],
        leading=cfg["body_size"] + 3,
        textColor=cfg["text"],
        spaceBefore=4,
        spaceAfter=1,
        keepWithNext=True,
    )
    meta_style = ParagraphStyle(
        "CVMeta",
        parent=styles["Normal"],
        fontName=cfg["font_italic"],
        fontSize=cfg["body_size"] - 0.5,
        leading=cfg["body_size"] + 2,
        textColor=cfg["muted"],
        spaceAfter=2,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "CVBody",
        parent=styles["Normal"],
        fontName=cfg["font"],
        fontSize=cfg["body_size"],
        leading=cfg["body_size"] + 3.2,
        textColor=cfg["text"],
        spaceAfter=3,
    )
    bullet_style = ParagraphStyle(
        "CVBullet",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=1.8,
    )

    story: list = []

    def add_section_heading(title: str) -> None:
        story.append(Paragraph(_safe(title.upper()), heading_style))
        story.append(HRFlowable(width="100%", thickness=0.8, color=cfg["accent"], spaceAfter=4))

    # Header block (plain single column — no layout tables or text boxes)
    story.append(Paragraph(_safe(draft.full_name or "Candidate CV"), name_style))
    if draft.headline:
        story.append(Paragraph(_safe(draft.headline), headline_style))
    contact_parts = [p for p in [draft.email, draft.phone, draft.location, *draft.links] if p]
    if contact_parts:
        story.append(Paragraph(_safe("  |  ".join(contact_parts)), contact_style))

    # Render sections in the tailored order decided by WriterAgent.
    order = draft.section_order or [
        "summary", "skills", "experience", "projects", "education", "certifications", "languages"
    ]
    rendered_sections: set[str] = set()
    for section in [*order, "summary", "skills", "experience", "projects", "education", "certifications", "languages"]:
        sec = section.lower()
        if sec in rendered_sections:
            continue
        rendered_sections.add(sec)

        if sec == "summary" and draft.summary.strip():
            add_section_heading("Professional Summary")
            story.append(Paragraph(_safe(draft.summary), body_style))

        elif sec == "skills" and draft.skills:
            add_section_heading("Skills")
            grouped: dict[str, list[str]] = {}
            for sk in draft.skills:
                grouped.setdefault(sk.category or "Core Skills", []).append(sk.name)
            for cat, names in grouped.items():
                line = f"<b>{_safe(cat)}:</b> {_safe(', '.join(names))}" if len(grouped) > 1 else _safe(", ".join(names))
                story.append(Paragraph(line, body_style))

        elif sec == "experience" and draft.experiences:
            add_section_heading("Experience")
            for exp in draft.experiences:
                dates = " - ".join(p for p in [exp.start_date, exp.end_date] if p)
                header_bits = [p for p in [exp.title, exp.employer] if p]
                story.append(Paragraph(_safe(" — ".join(header_bits)), role_style))
                sub_bits = [p for p in [dates, exp.location] if p]
                if sub_bits:
                    story.append(Paragraph(_safe("  |  ".join(sub_bits)), meta_style))
                for b in exp.bullets:
                    story.append(Paragraph(f"&bull; {_safe(b.text)}", bullet_style))
                story.append(Spacer(1, 2))

        elif sec == "projects" and draft.projects:
            add_section_heading("Projects")
            for proj in draft.projects:
                title_bits = [p for p in [proj.name, proj.role] if p]
                story.append(Paragraph(_safe(" — ".join(title_bits)), role_style))
                sub_bits = [p for p in [proj.dates, ", ".join(proj.tech_stack)] if p]
                if sub_bits:
                    story.append(Paragraph(_safe("  |  ".join(sub_bits)), meta_style))
                for b in proj.bullets:
                    story.append(Paragraph(f"&bull; {_safe(b.text)}", bullet_style))
                story.append(Spacer(1, 2))

        elif sec == "education" and draft.education:
            add_section_heading("Education")
            for edu in draft.education:
                deg = " ".join(p for p in [edu.degree, edu.field_of_study] if p)
                dates = " - ".join(p for p in [edu.start_date, edu.end_date] if p)
                story.append(Paragraph(_safe(f"{deg} — {edu.institution}".strip(" —")), role_style))
                if dates:
                    story.append(Paragraph(_safe(dates), meta_style))
                for d in edu.details:
                    story.append(Paragraph(f"&bull; {_safe(d.text)}", bullet_style))

        elif sec == "certifications" and draft.certifications:
            add_section_heading("Certifications")
            for cert in draft.certifications:
                parts = [p for p in [cert.name, cert.issuer, cert.date] if p]
                story.append(Paragraph(f"&bull; {_safe(' | '.join(parts))}", bullet_style))

        elif sec == "languages" and draft.languages:
            add_section_heading("Languages")
            story.append(Paragraph(_safe(", ".join(l.name for l in draft.languages)), body_style))

    doc.build(story)
    return buf.getvalue()
