"""Free test for the HTML export. No API calls, no cost.  Run:  python test_export.py"""
import base64
import io
import re

import matplotlib
matplotlib.use("Agg")
import pandas as pd

import agent
import tools
from export_deck import build_html, answer_to_html, LAYOUTS

df = pd.read_csv("data/test_1.csv")
region = df.groupby("Region")["Total Revenue"].sum().sort_values(ascending=False)
top, low = f"{region.iloc[0]:,.2f}", f"{region.iloc[-1]:,.2f}"


def png_of(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    return buf.getvalue()


# A record like the app keeps: real tool results and a real chart, hand-written answer text.
before = len(tools.figures)
chart_args = {"chart_type": "bar", "group_column": "Region", "value_column": "Total Revenue"}
chart_result = agent.run_tool("make_chart", chart_args, df).split("\n\nReminder:")[0]
sql_args = {"query": 'SELECT Region, SUM("Total Revenue") AS rev FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT 3'}
sql_result = agent.run_tool("run_sql", sql_args, df)
pngs = [png_of(f) for f in tools.figures[before:]]
assert len(pngs) == 1

history = [
    {
        "question": "What is the total revenue by region? <script>alert(1)</script>",
        "answer": (f"Sub-Saharan Africa has the highest revenue at {top}.\n\n"
                   f"- Sub-Saharan Africa: {top}\n- North America: {low}\n\n"
                   "Notes: **2017** covers only part of the year. <b>not bold</b>"),
        "tools": [{"tool": "make_chart", "inputs": chart_args, "result": chart_result},
                  {"tool": "run_sql", "inputs": sql_args, "result": sql_result}],
        "pngs": pngs,
    },
    {"question": "Total rows?", "answer": "There are 1,000 rows.", "tools": [], "pngs": []},
]

exec_page = build_html(history, "Executive Brief", "Sample sales data")
audit_page = build_html(history, "Full Audit Deck", "Sample sales data")

for name, page in (("Executive Brief", exec_page), ("Full Audit Deck", audit_page)):
    assert "<script" not in page.lower(), f"{name}: raw script tag in page"
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page, f"{name}: question must be escaped"
    assert "&lt;b&gt;not bold&lt;/b&gt;" in page, f"{name}: answer HTML must be escaped"
    assert "<strong>2017</strong>" in page, f"{name}: **bold** should render"
    assert top in page and low in page, f"{name}: answer figures missing"
    assert "Question 1" in page and "Question 2" in page and "2 questions" in page
    assert "http://" not in page and "https://" not in page, f"{name}: must be self-contained"
    assert "Reminder:" not in page
    m = re.search(r'src="data:image/png;base64,([A-Za-z0-9+/=]+)"', page)
    assert m and base64.b64decode(m.group(1)) == pngs[0], f"{name}: chart must be embedded unchanged"
    assert "Sample sales data" in page and "Demo project" in page
    assert page.count("<img") == 1

# layouts differ only by the tool section
assert "Tools used" not in exec_page and "SELECT Region" not in exec_page
assert "Tools used" in audit_page
assert "SQL that was run" in audit_page and 'SUM("Total Revenue")'.replace('"', "&quot;") in audit_page
assert top in audit_page.split("Tools used")[1], "tool table must hold the pandas figure"
assert "No tools were called for this answer." in audit_page

# answers are quoted in order, headline first, bullets as a list
html_answer = answer_to_html(history[0]["answer"])
assert html_answer.index("headline") < html_answer.index("<ul>") < html_answer.index("Notes:")

# empty session and bad layout
assert "No questions were asked" in build_html([], "Executive Brief")
try:
    build_html(history, "Slides")
except ValueError:
    pass
else:
    raise AssertionError("bad layout must raise")
assert LAYOUTS == ("Executive Brief", "Full Audit Deck")
print("PASS export: both layouts built, text escaped, chart embedded unchanged, figures match pandas")