"""Free test for the PowerPoint export. No API calls, no cost.  Run:  python test_export_pptx.py"""
import io
import re

import matplotlib
matplotlib.use("Agg")
import pandas as pd
from pptx import Presentation
from pptx.util import Emu

import agent
import tools
from export_pptx import build_pptx, LAYOUTS

df = pd.read_csv("data/test_1.csv")
region = df.groupby("Region")["Total Revenue"].sum().sort_values(ascending=False)
top, low = f"{region.iloc[0]:,.2f}", f"{region.iloc[-1]:,.2f}"

before = len(tools.figures)
chart_args = {"chart_type": "bar", "group_column": "Region", "value_column": "Total Revenue"}
chart_result = agent.run_tool("make_chart", chart_args, df).split("\n\nReminder:")[0]
sql_args = {"query": 'SELECT Region, SUM("Total Revenue") AS rev FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT 3'}
sql_result = agent.run_tool("run_sql", sql_args, df)
buf = io.BytesIO()
tools.figures[before].savefig(buf, format="png", dpi=150, bbox_inches="tight")
png = buf.getvalue()

LONG_BULLETS = [f"Country number {i}: a supporting figure with detail, 1,234,567.89 ({i}.00%)" for i in range(1, 41)]
history = [
    {
        "question": "What is the total revenue by region? <not html>",
        "answer": (f"Sub-Saharan Africa has the highest revenue at {top}.\n\n"
                   f"- Sub-Saharan Africa: {top}\n- North America: {low}\n\n"
                   "Notes: **2017** covers only part of the year."),
        "tools": [{"tool": "make_chart", "inputs": chart_args, "result": chart_result},
                  {"tool": "run_sql", "inputs": sql_args, "result": sql_result}],
        "pngs": [png],
    },
    {"question": "Total rows?", "answer": "There are 1,000 rows.", "tools": [], "pngs": []},
    {"question": "A very long answer", "answer": "Headline sentence.\n\n" + "\n".join("- " + b for b in LONG_BULLETS)
              + "\n\nNotes: final note.", "tools": [], "pngs": []},
]


def slide_texts(prs):
    out = []
    for s in prs.slides:
        out.append("\n".join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame))
    return out


def pictures(prs):
    return [sh.image.blob for s in prs.slides for sh in s.shapes if sh.shape_type == 13]


def plain(text):
    return re.sub(r"\*\*(.+?)\*\*", r"\1", re.sub(r"^[-*]\s+", "", text.strip()))


exec_prs = Presentation(io.BytesIO(build_pptx(history, "Executive Brief", "Sample sales data")))
audit_prs = Presentation(io.BytesIO(build_pptx(history, "Full Audit Deck", "Sample sales data")))

for name, prs in (("Executive Brief", exec_prs), ("Full Audit Deck", audit_prs)):
    texts = slide_texts(prs)
    everything = "\n".join(texts)
    assert "AI Data Analyst: session report" in texts[0] and "3 questions" in texts[0] and name in texts[0]
    assert "Sample sales data" in texts[0]
    assert "What is the total revenue by region? <not html>" in everything
    assert pictures(prs) == [png], f"{name}: chart must be embedded unchanged, once"
    # every answer line is quoted word for word (long answers may run over several slides)
    for item in history:
        for line in item["answer"].splitlines():
            if line.strip():
                assert plain(line) in everything, f"{name}: missing line {line[:40]!r}"
    assert "Reminder:" not in everything
    # nothing hangs off the slide
    for s in prs.slides:
        for sh in s.shapes:
            assert sh.left >= 0 and sh.top >= 0, "shape starts off the slide"
            assert sh.left + sh.width <= prs.slide_width + Emu(10), "shape runs off the right edge"
            assert sh.top + sh.height <= prs.slide_height + Emu(10), "shape runs off the bottom"

long_slides = [t for t in slide_texts(exec_prs) if "A very long answer" in t]
assert len(long_slides) >= 2, "a long answer must continue on more slides, not be cut"
assert any("(continued)" in t for t in long_slides)

exec_text = "\n".join(slide_texts(exec_prs))
audit_text = "\n".join(slide_texts(audit_prs))
assert "SELECT Region" not in exec_text and "Audit:" not in exec_text
assert len(audit_prs.slides) > len(exec_prs.slides)
assert "Audit: What is the total revenue by region?" in audit_text
assert 'SUM("Total Revenue")' in audit_text and "SQL that was run" in audit_text
assert top in audit_text.split("Audit:")[1], "tool result must hold the pandas figure"
assert "No tools were called for this answer." in audit_text

assert len(Presentation(io.BytesIO(build_pptx([], "Executive Brief"))).slides) == 1
try:
    build_pptx(history, "Slides")
except ValueError:
    pass
else:
    raise AssertionError("bad layout must raise")
assert LAYOUTS == ("Executive Brief", "Full Audit Deck")
print(f"PASS pptx: both layouts built ({len(exec_prs.slides)} and {len(audit_prs.slides)} slides), "
      "answers quoted in full, chart unchanged, nothing off the slide")