"""
llm_report/report_generator.py
─────────────────────────────────
Builds the actual PDF report, in memory (no temp files on disk).

Structure of the report:
    1. Branded header bar (wordmark + tagline, centered)
    2. Patient / Scan details — two-column panel cards with badge-style severity
    3. GradCAM heatmap image (if available)
    4. AI-generated narrative section (from llm.py)
    5. Footer disclaimer with a thin brand rule + page number

Designed to render as a single, professional-looking page: refined type
scale, consistent spacing, subtle card borders, and a severity "pill"
instead of plain colored text.

This file has no knowledge of FastAPI routes or the database — it just
takes plain data in and returns PDF bytes out.
"""

import base64
from io import BytesIO
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, HRFlowable
)
from reportlab.pdfgen import canvas as _canvas

# ── Palette ──────────────────────────────────────────────────────────────
BRAND        = colors.HexColor("#8a5a2b")   # primary brand brown
BRAND_DARK   = colors.HexColor("#3d2e1f")   # near-black brown for headings
BRAND_DEEP   = colors.HexColor("#5c3d20")   # deeper accent for card headers
MUTED        = colors.HexColor("#7a7a7a")
INK          = colors.HexColor("#232323")
HAIRLINE     = colors.HexColor("#e4dccf")
PANEL_BG     = colors.HexColor("#fbf8f4")
BANNER_BG    = colors.HexColor("#2b2118")   # dark banner behind wordmark

SEVERITY_STYLE = {
    "High":    (colors.HexColor("#c0392b"), colors.HexColor("#fbeae8")),
    "Medium":  (colors.HexColor("#b8860b"), colors.HexColor("#fbf3e0")),
    "Low":     (colors.HexColor("#2e7d32"), colors.HexColor("#e9f5ea")),
    "Unknown": (colors.HexColor("#6b6b6b"), colors.HexColor("#f0f0f0")),
}


def _header_footer(canvas: _canvas.Canvas, doc):
    """Draws the dark brand banner at the top and a slim footer rule + page label."""
    canvas.saveState()
    page_w, page_h = letter

    # ── Top banner ──
    banner_h = 0.95 * inch
    canvas.setFillColor(BANNER_BG)
    canvas.rect(0, page_h - banner_h, page_w, banner_h, stroke=0, fill=1)

    # thin gold rule under the banner
    canvas.setStrokeColor(BRAND)
    canvas.setLineWidth(1.6)
    canvas.line(0, page_h - banner_h, page_w, page_h - banner_h)

    # Wordmark, centered
    canvas.setFillColor(colors.HexColor("#f4ead9"))
    canvas.setFont("Helvetica-Bold", 25)
    canvas.drawCentredString(page_w / 2, page_h - 0.45 * inch, "KingDerm")

    canvas.setFillColor(colors.HexColor("#c9ad84"))
    canvas.setFont("Helvetica", 8.3)
    canvas.drawCentredString(
        page_w / 2, page_h - 0.68 * inch,
        "A I - A S S I S T E D   S K I N   L E S I O N   S C R E E N I N G   R E P O R T"
    )

    # ── Footer ──
    canvas.setStrokeColor(HAIRLINE)
    canvas.setLineWidth(0.6)
    canvas.line(0.65 * inch, 0.45 * inch, page_w - 0.65 * inch, 0.45 * inch)

    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(0.65 * inch, 0.32 * inch, "KingDerm — AI Skin Screening")
    canvas.drawRightString(page_w - 0.65 * inch, 0.32 * inch, f"Page {doc.page}")

    canvas.restoreState()


def build_pdf_report(
    username: str,
    email: str,
    image_name: str,
    disease_code: str,
    full_name: str,
    confidence: float,
    severity: str,
    prediction_time: datetime,
    gradcam_base64: str | None,
    ai_explanation: str | None = None,
    ai_precautions: str | None = None,
) -> bytes:
    """Returns the finished PDF as raw bytes, ready to stream back to the client."""

    is_uncertain = (severity == "Unknown")

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        topMargin=1.25 * inch, bottomMargin=0.7 * inch,
        leftMargin=0.65 * inch, rightMargin=0.65 * inch,
    )

    styles = getSampleStyleSheet()

    meta_style = ParagraphStyle(
        "Meta", parent=styles["Normal"], fontSize=8.7,
        textColor=MUTED, alignment=TA_CENTER, spaceAfter=14,
    )
    card_title_style = ParagraphStyle(
        "CardTitle", parent=styles["Normal"], fontSize=9.5,
        textColor=colors.white, fontName="Helvetica-Bold",
    )
    section_style = ParagraphStyle(
        "Section", parent=styles["Heading2"],
        textColor=BRAND_DARK, fontName="Helvetica-Bold",
        fontSize=12.5, spaceBefore=14, spaceAfter=7,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=9.6,
        leading=14.5, textColor=INK,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer", parent=styles["Normal"], fontSize=7.8,
        textColor=MUTED, leading=11.5, alignment=TA_CENTER,
    )
    label_style = ParagraphStyle(
        "Label", parent=styles["Normal"], fontSize=8.6,
        textColor=BRAND, fontName="Helvetica-Bold",
    )
    value_style = ParagraphStyle(
        "Value", parent=styles["Normal"], fontSize=9.4,
        textColor=INK,
    )

    story = []

    # ── Generated-on line ──
    story.append(Paragraph(
        f"Report generated&nbsp;&nbsp;&#8226;&nbsp;&nbsp;{datetime.now().strftime('%d %b %Y, %I:%M %p')}",
        meta_style
    ))

    # ── Patient info + Scan details, two branded cards side by side ──
    patient_rows = [
        [Paragraph("Name", label_style), Paragraph(username, value_style)],
        [Paragraph("Email", label_style), Paragraph(email, value_style)],
    ]

    sev_color, sev_bg = SEVERITY_STYLE.get(severity, SEVERITY_STYLE["Unknown"])
    severity_pill = Table(
        [[Paragraph(
            f'<font color="{sev_color.hexval()}"><b>&nbsp;{severity.upper()}&nbsp;</b></font>',
            ParagraphStyle("Pill", parent=styles["Normal"], fontSize=8.6)
        )]],
        colWidths=[0.9 * inch],
    )
    severity_pill.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), sev_bg),
        ("BOX", (0, 0), (-1, -1), 0.6, sev_color),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ]))

    scan_rows = [
        [Paragraph("Image file", label_style), Paragraph(image_name, value_style)],
        [Paragraph("Scan date", label_style),
         Paragraph(prediction_time.strftime("%d %b %Y, %I:%M %p"), value_style)],
        [Paragraph("Condition", label_style),
         Paragraph("Uncertain" if is_uncertain else full_name, value_style)],
        [Paragraph("Confidence", label_style),
         Paragraph(f"<b>{confidence:.2f}%</b>", value_style)],
        [Paragraph("Severity", label_style), severity_pill],
    ]

    def panel_card(title, rows, col_widths):
        header = Table(
            [[Paragraph(title.upper(), card_title_style)]],
            colWidths=[sum(col_widths)],
        )
        header.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BRAND_DEEP),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ]))

        body = Table(rows, colWidths=col_widths)
        body.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PANEL_BG),
            ("LINEBELOW", (0, 0), (-1, -2), 0.5, HAIRLINE),
            ("TOPPADDING", (0, 0), (-1, -1), 6.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))

        wrapper = Table([[header], [body]], colWidths=[sum(col_widths)])
        wrapper.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.75, HAIRLINE),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        return wrapper

    patient_card = panel_card("Patient Information", patient_rows, [1.0 * inch, 2.2 * inch])
    scan_card = panel_card("Scan Details", scan_rows, [1.0 * inch, 2.2 * inch])

    two_col = Table([[patient_card, scan_card]], colWidths=[3.35 * inch, 3.35 * inch])
    two_col.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, 0), 12),
    ]))
    story.append(two_col)
    story.append(Spacer(1, 6))

    # ── GradCAM image ──
    if gradcam_base64:
        story.append(Paragraph("GradCAM &mdash; Model Attention Heatmap", section_style))
        story.append(Paragraph(
            "Highlighted regions indicate areas of the image that most influenced the AI's prediction.",
            body_style
        ))
        story.append(Spacer(1, 6))
        try:
            img_bytes = base64.b64decode(gradcam_base64)
            img_buffer = BytesIO(img_bytes)
            img = Image(img_buffer, width=1.7 * inch, height=1.7 * inch)
            framed = Table([[img]], colWidths=[1.9 * inch])
            framed.setStyle(TableStyle([
                ("BOX", (0, 0), (-1, -1), 1, HAIRLINE),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ]))
            outer = Table([[framed]], colWidths=[7.0 * inch])
            outer.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
            story.append(outer)
        except Exception:
            story.append(Paragraph("(GradCAM image could not be rendered.)", disclaimer_style))
        story.append(Spacer(1, 4))

    # ── AI narrative ──
    story.append(Paragraph("AI-Generated Explanation", section_style))
    story.append(Paragraph(
        ai_explanation or "AI explanation was not generated for this prediction.",
        body_style
    ))

    story.append(Paragraph("Precautions &amp; Recommended Next Steps", section_style))
    story.append(Paragraph(
        ai_precautions or "Please review the structured results above with a dermatologist.",
        body_style
    ))

    # ── Disclaimer ──
    story.append(Spacer(1, 16))
    story.append(HRFlowable(width="100%", color=HAIRLINE, thickness=0.6))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "This report was generated by an AI screening tool for educational and informational "
        "purposes only. It is not a medical diagnosis and is not a substitute for evaluation by a "
        "qualified dermatologist or physician. Please consult a healthcare professional for any "
        "concerns about your skin health.",
        disclaimer_style
    ))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return buffer.getvalue()
