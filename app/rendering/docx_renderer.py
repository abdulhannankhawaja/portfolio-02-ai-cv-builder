"""Editable DOCX renderer producing ATS-friendly, single-column Word documents.

Matches the exact content and theme choices of `pdf_renderer.py` without using
layout tables, text boxes, or embedded images.
"""

from __future__ import annotations

from io import BytesIO

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from app.schemas import CVDraft, TemplateName


def _theme_config(template: TemplateName) -> dict:
    if template == TemplateName.MODERN:
        return {
            "font": "Calibri",
            "accent_hex": "1E3A8A",
            "accent_rgb": RGBColor(0x1E, 0x3A, 0x8A),
            "muted_rgb": RGBColor(0x4B, 0x55, 0x63),
            "name_pt": 18,
            "heading_pt": 10.5,
            "body_pt": 10,
            "margin": 0.6,
        }
    return {
        "font": "Georgia",
        "accent_hex": "1F2937",
        "accent_rgb": RGBColor(0x1F, 0x29, 0x37),
        "muted_rgb": RGBColor(0x37, 0x41, 0x51),
        "name_pt": 18,
        "heading_pt": 11,
        "body_pt": 10,
        "margin": 0.65,
    }


def _add_bottom_border(paragraph, color_hex: str) -> None:
    """Add a clean bottom rule under a section heading (native Word XML border)."""
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), color_hex)
    pBdr.append(bottom)
    pPr.append(pBdr)


def render_cv_docx(draft: CVDraft, template: TemplateName = TemplateName.CLASSIC) -> bytes:
    """Render a `CVDraft` into editable, single-column ATS-friendly DOCX bytes."""
    cfg = _theme_config(template)
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.55)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(cfg["margin"])
        section.right_margin = Inches(cfg["margin"])

    normal = doc.styles["Normal"]
    normal.font.name = cfg["font"]
    normal.font.size = Pt(cfg["body_pt"])

    def add_heading(title: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(title.upper())
        run.bold = True
        run.font.name = cfg["font"]
        run.font.size = Pt(cfg["heading_pt"])
        run.font.color.rgb = cfg["accent_rgb"]
        _add_bottom_border(p, cfg["accent_hex"])

    def add_bullet(text: str) -> None:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.5)
        run = p.add_run(text.strip())
        run.font.name = cfg["font"]
        run.font.size = Pt(cfg["body_pt"])

    def add_role_header(title_line: str, meta_line: str = "") -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title_line)
        r.bold = True
        r.font.name = cfg["font"]
        r.font.size = Pt(cfg["body_pt"])
        if meta_line:
            mp = doc.add_paragraph()
            mp.paragraph_format.space_before = Pt(0)
            mp.paragraph_format.space_after = Pt(2)
            mp.paragraph_format.keep_with_next = True
            mr = mp.add_run(meta_line)
            mr.italic = True
            mr.font.name = cfg["font"]
            mr.font.size = Pt(cfg["body_pt"] - 0.5)
            mr.font.color.rgb = cfg["muted_rgb"]

    # Header block
    name_p = doc.add_paragraph()
    name_p.paragraph_format.space_after = Pt(2)
    nr = name_p.add_run(draft.full_name or "Candidate CV")
    nr.bold = True
    nr.font.name = cfg["font"]
    nr.font.size = Pt(cfg["name_pt"])
    nr.font.color.rgb = cfg["accent_rgb"]

    if draft.headline:
        hp = doc.add_paragraph()
        hp.paragraph_format.space_after = Pt(2)
        hr = hp.add_run(draft.headline)
        hr.font.name = cfg["font"]
        hr.font.size = Pt(cfg["body_pt"] + 0.5)
        hr.font.color.rgb = cfg["muted_rgb"]

    contact = "  |  ".join(p for p in [draft.email, draft.phone, draft.location, *draft.links] if p)
    if contact:
        cp = doc.add_paragraph()
        cp.paragraph_format.space_after = Pt(6)
        cr = cp.add_run(contact)
        cr.font.name = cfg["font"]
        cr.font.size = Pt(cfg["body_pt"] - 0.5)
        cr.font.color.rgb = cfg["muted_rgb"]

    # Tailored section order (identical to PDF)
    order = draft.section_order or [
        "summary", "skills", "experience", "projects", "education", "certifications", "languages"
    ]
    rendered: set[str] = set()
    for section in [*order, "summary", "skills", "experience", "projects", "education", "certifications", "languages"]:
        sec = section.lower()
        if sec in rendered:
            continue
        rendered.add(sec)

        if sec == "summary" and draft.summary.strip():
            add_heading("Professional Summary")
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(draft.summary.strip())
            r.font.name = cfg["font"]
            r.font.size = Pt(cfg["body_pt"])

        elif sec == "skills" and draft.skills:
            add_heading("Skills")
            grouped: dict[str, list[str]] = {}
            for sk in draft.skills:
                grouped.setdefault(sk.category or "Core Skills", []).append(sk.name)
            for cat, names in grouped.items():
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(2)
                if len(grouped) > 1:
                    rc = p.add_run(f"{cat}: ")
                    rc.bold = True
                    rc.font.name = cfg["font"]
                    rc.font.size = Pt(cfg["body_pt"])
                rv = p.add_run(", ".join(names))
                rv.font.name = cfg["font"]
                rv.font.size = Pt(cfg["body_pt"])

        elif sec == "experience" and draft.experiences:
            add_heading("Experience")
            for exp in draft.experiences:
                dates = " - ".join(p for p in [exp.start_date, exp.end_date] if p)
                meta = "  |  ".join(p for p in [dates, exp.location] if p)
                add_role_header(" — ".join(p for p in [exp.title, exp.employer] if p), meta)
                for b in exp.bullets:
                    add_bullet(b.text)

        elif sec == "projects" and draft.projects:
            add_heading("Projects")
            for proj in draft.projects:
                meta = "  |  ".join(p for p in [proj.dates, ", ".join(proj.tech_stack)] if p)
                add_role_header(" — ".join(p for p in [proj.name, proj.role] if p), meta)
                for b in proj.bullets:
                    add_bullet(b.text)

        elif sec == "education" and draft.education:
            add_heading("Education")
            for edu in draft.education:
                deg = " ".join(p for p in [edu.degree, edu.field_of_study] if p)
                dates = " - ".join(p for p in [edu.start_date, edu.end_date] if p)
                add_role_header(f"{deg} — {edu.institution}".strip(" —"), dates)
                for d in edu.details:
                    add_bullet(d.text)

        elif sec == "certifications" and draft.certifications:
            add_heading("Certifications")
            for cert in draft.certifications:
                add_bullet(" | ".join(p for p in [cert.name, cert.issuer, cert.date] if p))

        elif sec == "languages" and draft.languages:
            add_heading("Languages")
            p = doc.add_paragraph()
            r = p.add_run(", ".join(l.name for l in draft.languages))
            r.font.name = cfg["font"]
            r.font.size = Pt(cfg["body_pt"])

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()
