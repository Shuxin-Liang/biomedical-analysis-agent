"""Lay out a reviewed Project 4 Markdown report as a standalone PDF."""
import argparse
from html import escape
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, LongTable, Paragraph, SimpleDocTemplate, TableStyle


INK = colors.HexColor("#20303C")
TEAL = colors.HexColor("#14675D")
MUTED = colors.HexColor("#4B5D69")
PALE = colors.HexColor("#EDF4F2")
RULE = colors.HexColor("#D7E3E1")
LINK = r"\[([^\]\n]+)\]\(((?:[^()\n]|\([^()\n]*\))+)\)"
INLINE = re.compile(rf"{LINK}|\*\*([^*\n]+)\*\*|`([^`\n]+)`")
FIGURE = re.compile(rf"!{LINK}")
HEADING = re.compile(r"^(#{1,3})\s+(.+)$")


def inline(text):
    pieces = []
    end = 0
    for match in INLINE.finditer(text):
        pieces.append(escape(text[end:match.start()]))
        label, link, bold, code = match.groups()
        if label is not None:
            if link.startswith(("https://", "http://")):
                pieces.append(f'<link href="{escape(link, quote=True)}" color="#14675D">{escape(label)}</link>')
            else:
                pieces.append(f"{escape(label)} <font color='#4B5D69'>({escape(link)})</font>")
        elif bold is not None:
            pieces.append(f"<b>{escape(bold)}</b>")
        else:
            pieces.append(f'<font face="Courier" size="9">{escape(code)}</font>')
        end = match.end()
    pieces.append(escape(text[end:]))
    return "".join(pieces)


def page_frame(canvas, doc):
    left, right = doc.leftMargin, letter[0] - doc.rightMargin
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(left, 760, "PROJECT 4 / BIOMEDICAL ANALYSIS")
    canvas.drawRightString(right, 27, str(doc.page))
    canvas.setStrokeColor(RULE)
    canvas.line(left, 751, right, 751)
    canvas.line(left, 39, right, 39)


def render_pdf(markdown):
    markdown = Path(markdown).resolve(strict=True)
    output = markdown.with_suffix(".pdf")
    lines = markdown.read_text(encoding="utf-8").splitlines()
    body = ParagraphStyle("Body", fontName="Helvetica", fontSize=10, leading=14, textColor=INK, spaceAfter=7)
    title = ParagraphStyle("Title", parent=body, fontName="Helvetica-Bold", fontSize=23, leading=27,
                           spaceAfter=12, keepWithNext=True)
    heading = ParagraphStyle("Heading", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=17,
                             textColor=TEAL, spaceBefore=12, spaceAfter=5, keepWithNext=True)
    subheading = ParagraphStyle("Subheading", parent=heading, fontSize=11, leading=14, spaceBefore=7)
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=12, bulletIndent=0, spaceAfter=5)
    caption = ParagraphStyle("Caption", parent=body, fontName="Helvetica-Bold", fontSize=9, leading=12,
                             textColor=MUTED, spaceBefore=5, spaceAfter=12)
    cell = ParagraphStyle("Cell", parent=body, fontSize=9, leading=12, spaceAfter=0)
    captions = {"confusion": "Confusion matrix", "atac_umap": "ATAC UMAP", "paired_umap": "Paired RNA and ATAC UMAP"}

    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        doc = SimpleDocTemplate(str(staged), pagesize=letter, leftMargin=51, rightMargin=51,
                                topMargin=55, bottomMargin=52, title=markdown.stem, author="Project 4")
        story = []
        index = 0
        while index < len(lines):
            line = lines[index].strip()
            index += 1
            if not line:
                continue
            if match := HEADING.match(line):
                story.append(Paragraph(inline(match[2]), (title, heading, subheading)[len(match[1]) - 1]))
            elif match := FIGURE.fullmatch(line):
                label, relative = match.groups()
                path = (markdown.parent / relative).resolve()
                if not path.is_relative_to(markdown.parent):
                    raise ValueError(f"Report figure points outside its output folder: {relative}")
                if not path.is_file():
                    raise FileNotFoundError(f"Report figure is missing: {path}")
                width, height = ImageReader(str(path)).getSize()
                height_limit = doc.height * (.41 if label in captions else .79)
                scale = min((doc.width - 12) / width, height_limit / height)
                label = captions.get(label, label.replace("slide_", "Test slide "))
                items = [Image(str(path), width * scale, height * scale), Paragraph(escape(label), caption)]
                if story and isinstance(story[-1], Paragraph) and story[-1].getPlainText() == "Figures":
                    items.insert(0, story.pop())
                story.append(KeepTogether(items))
            elif line.startswith("|") and line.endswith("|"):
                rows = []
                while True:
                    cells = [value.strip() for value in line[1:-1].split("|")]
                    if not all(re.fullmatch(r":?-+:?", value) for value in cells):
                        rows.append([Paragraph(inline(value), cell) for value in cells])
                    if index == len(lines) or not re.fullmatch(r"\|.*\|", lines[index].strip()):
                        break
                    line = lines[index].strip()
                    index += 1
                widths = [doc.width * .77, doc.width * .23] if len(rows[0]) == 2 else None
                table = LongTable(rows, colWidths=widths, repeatRows=1, hAlign="LEFT", spaceAfter=7)
                table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), PALE),
                                           ("LINEBELOW", (0, 0), (-1, 0), .7, TEAL),
                                           ("LINEBELOW", (0, 1), (-1, -1), .35, RULE),
                                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                           ("TOPPADDING", (0, 0), (-1, -1), 4),
                                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
                story.append(table)
            elif line.startswith("- "):
                story.append(Paragraph(inline(line[2:]), bullet, bulletText="•"))
            else:
                story.append(Paragraph(inline(line), body))
        doc.build(story, onFirstPage=page_frame, onLaterPages=page_frame)
        staged.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("markdown", nargs="+", type=Path)
    for source in parser.parse_args().markdown:
        print(render_pdf(source))
