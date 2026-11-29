import html
import re
from datetime import datetime
from io import BytesIO
from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

FONT_NAME = "RasdNotoSansArabic"
FONT_BOLD_NAME = "RasdNotoSansArabicBold"
FONT_PATH = Path(__file__).parent / "assets" / "fonts" / "NotoSansArabic-Regular.ttf"
FONT_BOLD_PATH = Path(__file__).parent / "assets" / "fonts" / "NotoSansArabic-Bold.ttf"
ACCENT = colors.HexColor("#0F9D7A")
NAVY = colors.HexColor("#17334B")
MUTED = colors.HexColor("#5F7182")
PALE = colors.HexColor("#EEF6F5")
GRID = colors.HexColor("#DCE7EA")
INLINE_MARKDOWN = re.compile(r"(\*\*.+?\*\*|`.+?`|\*.+?\*)")


class PDFReportError(RuntimeError):
    """Raised when an executive report cannot be rendered as a PDF."""


def _register_font():
    registered_fonts = set(pdfmetrics.getRegisteredFontNames())
    if {FONT_NAME, FONT_BOLD_NAME}.issubset(registered_fonts):
        return
    if not FONT_PATH.is_file():
        raise PDFReportError("ملف خط التقرير العربي غير موجود.")
    if not FONT_BOLD_PATH.is_file():
        raise PDFReportError("ملف الخط العريض للتقرير العربي غير موجود.")
    try:
        if FONT_NAME not in registered_fonts:
            pdfmetrics.registerFont(TTFont(FONT_NAME, str(FONT_PATH)))
        if FONT_BOLD_NAME not in registered_fonts:
            pdfmetrics.registerFont(TTFont(FONT_BOLD_NAME, str(FONT_BOLD_PATH)))
        pdfmetrics.registerFontFamily(
            FONT_NAME,
            normal=FONT_NAME,
            bold=FONT_BOLD_NAME,
            italic=FONT_NAME,
            boldItalic=FONT_BOLD_NAME,
        )
    except Exception as exc:
        raise PDFReportError("تعذّر تحميل خط التقرير العربي.") from exc


def _rtl_text(value):
    text = str(value)
    return html.escape(get_display(arabic_reshaper.reshape(text), base_dir="R"))


def _inline_markup(value):
    parts = []
    for token in INLINE_MARKDOWN.split(str(value)):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            parts.append(f"<b>{_rtl_text(token[2:-2])}</b>")
        elif token.startswith("`") and token.endswith("`"):
            parts.append(f'<font color="#52687A">{_rtl_text(token[1:-1])}</font>')
        elif token.startswith("*") and token.endswith("*"):
            parts.append(f"<i>{_rtl_text(token[1:-1])}</i>")
        else:
            parts.append(_rtl_text(token))
    return "".join(parts)


def _table_cells(lines, body_style, header_style, available_width):
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        rows.append(cells)
    if not rows:
        return None

    column_count = max(map(len, rows))
    normalized = [row + [""] * (column_count - len(row)) for row in rows]
    rendered = []
    for row_index, row in enumerate(normalized):
        style = header_style if row_index == 0 else body_style
        rendered.append([Paragraph(_inline_markup(cell), style) for cell in reversed(row)])

    widths = [available_width / column_count] * column_count
    table = Table(rendered, colWidths=widths, repeatRows=1, hAlign="RIGHT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return table


def _markdown_story(markdown, styles):
    story = []
    paragraph_lines = []
    lines = str(markdown).replace("\r\n", "\n").splitlines()
    index = 0

    def flush_paragraph():
        if paragraph_lines:
            text = " ".join(line.strip() for line in paragraph_lines)
            story.append(Paragraph(_inline_markup(text), styles["body"]))
            story.append(Spacer(1, 7))
            paragraph_lines.clear()

    while index < len(lines):
        line = lines[index].strip()
        if not line:
            flush_paragraph()
            index += 1
            continue

        if line.startswith("|"):
            flush_paragraph()
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            table = _table_cells(
                table_lines,
                styles["table_cell"],
                styles["table_header"],
                styles["available_width"],
            )
            if table:
                story.extend((table, Spacer(1, 12)))
            continue

        heading = re.match(r"^(#{1,3})\s+(.+)$", line)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            style = styles[f"h{level}"]
            story.append(Paragraph(_inline_markup(heading.group(2)), style))
            story.append(Spacer(1, 3))
            index += 1
            continue

        bullet = re.match(r"^(?:[-*]\s+|\d+[.)]\s+)(.+)$", line)
        if bullet:
            flush_paragraph()
            story.append(Paragraph(f"• {_inline_markup(bullet.group(1))}", styles["bullet"]))
            story.append(Spacer(1, 3))
            index += 1
            continue

        paragraph_lines.append(line.removeprefix("> ").strip())
        index += 1

    flush_paragraph()
    return story


def _page_decor(canvas, document):
    canvas.saveState()
    page_width, _ = A4
    canvas.setFillColor(ACCENT)
    canvas.rect(0, A4[1] - 8, page_width, 8, fill=1, stroke=0)
    canvas.setStrokeColor(GRID)
    canvas.line(document.leftMargin, 29, page_width - document.rightMargin, 29)
    canvas.setFont(FONT_NAME, 8)
    footer = get_display(
        arabic_reshaper.reshape(f"رصد | التقرير التنفيذي · {document.page}"),
        base_dir="R",
    )
    canvas.setFillColor(MUTED)
    canvas.drawRightString(page_width - document.rightMargin, 16, footer)
    canvas.restoreState()


def build_executive_pdf(markdown, primary, country, review_count):
    _register_font()
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=46,
        bottomMargin=45,
        title=f"Rasd Executive Report - {primary}",
        author="Rasd",
    )
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "RasdTitle", parent=base["Title"], fontName=FONT_BOLD_NAME, fontSize=22,
            leading=30, textColor=NAVY, alignment=TA_RIGHT, wordWrap="RTL",
        ),
        "subtitle": ParagraphStyle(
            "RasdSubtitle", parent=base["Normal"], fontName=FONT_NAME, fontSize=10,
            leading=16, textColor=MUTED, alignment=TA_RIGHT, wordWrap="RTL",
        ),
        "body": ParagraphStyle(
            "RasdBody", parent=base["BodyText"], fontName=FONT_NAME, fontSize=10,
            leading=17, textColor=NAVY, alignment=TA_RIGHT, wordWrap="RTL",
            spaceAfter=2,
        ),
        "bullet": ParagraphStyle(
            "RasdBullet", parent=base["BodyText"], fontName=FONT_NAME, fontSize=10,
            leading=17, textColor=NAVY, alignment=TA_RIGHT, wordWrap="RTL",
            rightIndent=10,
        ),
        "h1": ParagraphStyle(
            "RasdH1", parent=base["Heading1"], fontName=FONT_BOLD_NAME, fontSize=16,
            leading=23, textColor=NAVY, alignment=TA_RIGHT, wordWrap="RTL",
            spaceBefore=10, spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "RasdH2", parent=base["Heading2"], fontName=FONT_BOLD_NAME, fontSize=13,
            leading=20, textColor=ACCENT, alignment=TA_RIGHT, wordWrap="RTL",
            spaceBefore=8, spaceAfter=5,
        ),
        "h3": ParagraphStyle(
            "RasdH3", parent=base["Heading3"], fontName=FONT_BOLD_NAME, fontSize=11,
            leading=18, textColor=NAVY, alignment=TA_RIGHT, wordWrap="RTL",
            spaceBefore=6, spaceAfter=4,
        ),
        "table_header": ParagraphStyle(
            "RasdTableHeader", parent=base["BodyText"], fontName=FONT_BOLD_NAME,
            fontSize=8, leading=12, textColor=colors.white, alignment=TA_RIGHT,
            wordWrap="RTL",
        ),
        "table_cell": ParagraphStyle(
            "RasdTableCell", parent=base["BodyText"], fontName=FONT_NAME,
            fontSize=8, leading=12, textColor=NAVY, alignment=TA_RIGHT,
            wordWrap="RTL",
        ),
        "metadata": ParagraphStyle(
            "RasdMetadata", parent=base["BodyText"], fontName=FONT_NAME,
            fontSize=9, leading=14, textColor=NAVY, alignment=TA_RIGHT,
            wordWrap="RTL",
        ),
        "available_width": document.width,
    }

    story = [
        Paragraph(_rtl_text("رصد | التقرير التنفيذي"), styles["title"]),
        Paragraph(_rtl_text("تحليل مراجعات التطبيقات ومقارنة المنافسين"), styles["subtitle"]),
        Spacer(1, 14),
    ]
    metadata_rows = [
        [Paragraph(_rtl_text(primary), styles["metadata"]), Paragraph(_rtl_text("التطبيق الرئيسي"), styles["metadata"])],
        [Paragraph(_rtl_text(country), styles["metadata"]), Paragraph(_rtl_text("سوق Google Play"), styles["metadata"])],
        [Paragraph(_rtl_text(f"{review_count:,}"), styles["metadata"]), Paragraph(_rtl_text("عدد المراجعات"), styles["metadata"])],
        [Paragraph(_rtl_text(datetime.now().strftime("%Y-%m-%d %H:%M")), styles["metadata"]), Paragraph(_rtl_text("تاريخ إنشاء التقرير"), styles["metadata"])],
    ]
    metadata = Table(metadata_rows, colWidths=[document.width * 0.68, document.width * 0.32], hAlign="RIGHT")
    metadata.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend((metadata, Spacer(1, 18)))
    story.extend(_markdown_story(markdown, styles))

    try:
        document.build(story, onFirstPage=_page_decor, onLaterPages=_page_decor)
    except Exception as exc:
        raise PDFReportError("تعذّر تنسيق التقرير التنفيذي بصيغة PDF.") from exc
    return buffer.getvalue()
