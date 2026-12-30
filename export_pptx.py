"""Session export as an editable PowerPoint file (.pptx), built in memory from the session record.

Same rules as the HTML export: no model calls, nothing stored, each answer quoted word for word,
charts are the pictures the tools drew. Executive Brief = a title slide plus one slide per question.
Full Audit Deck = the same, plus slides showing every tool call, its inputs, any SQL and its full result.
"""
import io
import math
import re
from datetime import datetime, timezone

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

LAYOUTS = ("Executive Brief", "Full Audit Deck")
from export_deck import privacy_headline, privacy_audit_lines

SLIDE_W, SLIDE_H = 13.333, 7.5
BLUE = RGBColor(0x00, 0x44, 0xFF)
DARK = RGBColor(0x1B, 0x1F, 0x24)
GREY = RGBColor(0x55, 0x55, 0x55)
FOOTER = "Demo project. Figures were calculated with pandas by the tools; answers are quoted as written. Check anything important yourself."

CHARS_WITH_CHART = 1150     # text that fits beside a chart
CHARS_FULL = 1700           # text that fits on a slide with no chart
AUDIT_LINES = 28            # wrapped lines of monospace text per audit slide
AUDIT_WRAP = 135            # characters per line at the audit font size


def parse_answer(answer):
    """Split an answer into (kind, text): the first paragraph is the headline, '-' lines are bullets."""
    items, first = [], True
    for line in answer.strip().splitlines():
        s = line.strip()
        if not s:
            continue
        if re.match(r"^[-*\u2022]\s+", s):
            items.append(("bullet", re.sub(r"^[-*\u2022]\s+", "", s)))
        else:
            items.append(("headline" if first else "para", s))
            first = False
    return items


def _runs(paragraph, text, size, bold=False, color=DARK, font="Calibri"):
    """Add text to a paragraph, turning **bold** into bold runs."""
    for i, piece in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not piece:
            continue
        run = paragraph.add_run()
        run.text = piece
        run.font.size = Pt(size)
        run.font.bold = bold or (i % 2 == 1)
        run.font.color.rgb = color
        run.font.name = font


def _box(slide, left, top, width, height):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    return tf


def _first_paragraph(tf, used):
    if not used:
        return tf.paragraphs[0]
    return tf.add_paragraph()


def _size_for(chars, budget):
    ratio = chars / budget
    return 18 if ratio <= 0.4 else 16 if ratio <= 0.6 else 14 if ratio <= 0.72 else 12


def _footer(slide, label):
    tf = _box(slide, 0.5, 7.0, 12.3, 0.35)
    _runs(tf.paragraphs[0], f"{label}   |   {FOOTER}", 9, color=GREY)


def _chunks(items, first_budget, budget):
    """Group answer items into slides without splitting an item (the first slide may share space with a chart)."""
    out, cur, used, limit = [], [], 0, first_budget
    for kind, text in items:
        if cur and used + len(text) > limit:
            out.append(cur)
            cur, used, limit = [], 0, budget
        cur.append((kind, text))
        used += len(text)
    if cur:
        out.append(cur)
    return out or [[]]


def _write_answer(tf, items, size):
    for n, (kind, text) in enumerate(items):
        p = _first_paragraph(tf, n)
        p.space_after = Pt(6)
        if kind == "headline":
            _runs(p, text, size + 2, bold=True)
        elif kind == "bullet":
            _runs(p, "\u2022  " + text, size)
        else:
            _runs(p, text, size)


def _title(slide, number, total, text):
    tf = _box(slide, 0.5, 0.25, 12.3, 1.2)
    _runs(tf.paragraphs[0], f"Question {number} of {total}", 11, bold=True, color=BLUE)
    p = tf.add_paragraph()
    _runs(p, text, 24 if len(text) <= 70 else 20 if len(text) <= 130 else 16, bold=True)


def _picture(slide, png, left, top, max_w, max_h):
    w, h = Image.open(io.BytesIO(png)).size
    scale = min(max_w / w, max_h / h)
    slide.shapes.add_picture(io.BytesIO(png), Inches(left), Inches(top),
                             Inches(w * scale), Inches(h * scale))


def _question_slides(prs, blank, i, n, item):
    pngs = item.get("pngs", [])
    items = parse_answer(item["answer"])
    first_budget = CHARS_WITH_CHART if pngs else CHARS_FULL
    parts = _chunks(items, first_budget, CHARS_FULL)
    for k, part in enumerate(parts):
        s = prs.slides.add_slide(blank)
        _title(s, i, n, item["question"] + (" (continued)" if k else ""))
        chars = sum(len(t) for _, t in part)
        if pngs and k == 0:
            _picture(s, pngs[0], 0.5, 1.6, 6.9, 5.2)
            tf = _box(s, 7.7, 1.6, 5.1, 5.2)
            budget = CHARS_WITH_CHART
        else:
            tf = _box(s, 0.5, 1.6, 12.3, 5.2)
            budget = CHARS_FULL
        _write_answer(tf, part, _size_for(chars, budget))
        _footer(s, f"Question {i}")
    for extra in pngs[1:]:
        s = prs.slides.add_slide(blank)
        _title(s, i, n, item["question"] + " (another chart)")
        _picture(s, extra, 0.5, 1.6, 12.3, 5.2)
        _footer(s, f"Question {i}")


def _audit_lines(tools):
    """(style, text) lines for every tool call: name, SQL, inputs and the full result."""
    if not tools:
        return [("plain", "No tools were called for this answer.")]
    lines = []
    for t in tools:
        inputs = dict(t["inputs"])
        lines.append(("head", t["tool"]))
        if t["tool"] == "run_sql" and "query" in inputs:
            lines.append(("plain", "SQL that was run:"))
            lines += [("mono", l) for l in str(inputs.pop("query")).splitlines()]
        if inputs:
            lines.append(("plain", "Inputs:"))
            lines += [("mono", f"{k}: {v}") for k, v in inputs.items()]
        lines.append(("plain", "Result:"))
        lines += [("mono", l) for l in t["result"].splitlines()]
        lines.append(("plain", ""))
    return lines


def _wrapped(text):
    return max(1, math.ceil(len(text) / AUDIT_WRAP))


def _audit_slides(prs, blank, i, n, item):
    lines = _audit_lines(item.get("tools", []))
    pages, cur, used = [], [], 0
    for style, text in lines:
        need = _wrapped(text)
        if cur and used + need > AUDIT_LINES:
            pages.append(cur)
            cur, used = [], 0
        cur.append((style, text))
        used += need
    pages.append(cur)
    for k, page in enumerate(pages):
        s = prs.slides.add_slide(blank)
        _title(s, i, n, "Audit: " + item["question"] + (" (continued)" if k else ""))
        tf = _box(s, 0.5, 1.6, 12.3, 5.2)
        for m, (style, text) in enumerate(page):
            p = _first_paragraph(tf, m)
            if style == "mono":
                _runs(p, text or " ", 10, font="Consolas")
            elif style == "head":
                _runs(p, text, 13, bold=True, color=BLUE)
            else:
                _runs(p, text or " ", 11, color=GREY)
        _footer(s, f"Audit, question {i}")


def _privacy_slide(prs, blank, info):
    """Full Audit Deck only: the percentage, the detail behind it, and the check for every answer."""
    head, rows = privacy_audit_lines(info)
    s = prs.slides.add_slide(blank)
    tf = _box(s, 0.5, 0.25, 12.3, 1.0)
    _runs(tf.paragraphs[0], "Privacy", 28, bold=True)
    body = _box(s, 0.5, 1.3, 12.3, 5.6)
    for n, line in enumerate(head):
        p = _first_paragraph(body, n)
        p.space_after = Pt(6)
        _runs(p, line, 13 if len(line) < 170 else 11)
    if rows:
        p = body.add_paragraph()
        p.space_before = Pt(8)
        _runs(p, "Check for every answer (masked values the AI used | messages searched | real values sent)", 12, bold=True, color=BLUE)
        for label, used, messages, sent in rows[:12]:
            q = body.add_paragraph()
            _runs(q, f"{label + ':':<13}{used:>12}  |  {messages:>3}  |  {sent}", 11, font="Consolas")
    _footer(s, "Privacy")


def build_pptx(history, layout, source_label="Uploaded CSV file", privacy=None):
    """Return the .pptx file as bytes. history is st.session_state["history"]."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    blank = prs.slide_layouts[6]
    n = len(history)
    when = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")

    s = prs.slides.add_slide(blank)
    tf = _box(s, 0.8, 2.3, 11.7, 3.0)
    _runs(tf.paragraphs[0], "AI Data Analyst: session report", 40, bold=True)
    p = tf.add_paragraph()
    _runs(p, f"{layout}  |  {n} question{'s' if n != 1 else ''}  |  Data: {source_label}  |  Generated {when}",
          16, color=GREY)
    if layout == "Executive Brief" and privacy_headline(privacy):
        _runs(tf.add_paragraph(), privacy_headline(privacy), 14, color=BLUE)
    if not n:
        _runs(tf.add_paragraph(), "No questions were asked in this session.", 16)
    _footer(s, "Session report")
    if layout == "Full Audit Deck":
        _privacy_slide(prs, blank, privacy)

    for i, item in enumerate(history, start=1):
        _question_slides(prs, blank, i, n, item)
    if layout == "Full Audit Deck":
        for i, item in enumerate(history, start=1):
            _audit_slides(prs, blank, i, n, item)

    prs.core_properties.title = "AI Data Analyst: session report"
    prs.core_properties.author = "AI Data Analyst demo"
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()