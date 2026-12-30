"""Session export: turn the session record into one self-contained HTML page.

No model calls and nothing stored. The page quotes each answer word for word, shows the chart the tools
drew, and (in the Full Audit layout) the tool calls and their results, including any SQL that was run.
Everything is built in memory from what the app already kept in st.session_state["history"].
"""
import base64
import html
import re
from datetime import datetime, timezone

LAYOUTS = ("Executive Brief", "Full Audit Deck")


def privacy_headline(info):
    """The one line the Executive Brief carries: the estimated percentage and nothing else."""
    if not info:
        return None
    line = "Privacy: personal columns were masked before the AI saw the data."
    if info.get("coverage_pct") is not None:
        line += f" Estimated coverage: {info['coverage_pct']:.1f}% (an estimate checked by a second detector, not a guarantee)."
    return line


def privacy_audit_lines(info):
    """Plain lines for the Full Audit Deck: the percentage, the detail behind it, and the check for every answer."""
    if not info:
        return ["Privacy: no columns were masked in this session. The AI received data from the file as uploaded."], []
    head = [f"Columns masked: {', '.join(info['columns'])}",
            f"Items masked: {info['masked_items']:,} ({info['distinct']:,} distinct values)"]
    if info.get("coverage_pct") is not None:
        scope = (f"a random {info['cells_checked']:,} of {info['cells_distinct']:,} distinct cell values" if info["sampled"]
                 else f"all {info['cells_distinct']:,} distinct cell values")
        head.append(f"Estimated coverage: {info['coverage_pct']:.1f}% ({info['leftovers']:,} possible leftover"
                    f"{'' if info['leftovers'] == 1 else 's'} flagged by Presidio, an independent detector, in {scope}; "
                    "an estimate, not a guarantee)")
    else:
        head.append("Estimated coverage: not available (the independent detector was not available)")
    if info["session_messages"]:
        sent = ("None of the real information was sent." if not info["session_codes_sent"] else
                f"{info['session_instances']} instance(s) of {len(info['session_codes_sent'])} real value(s) were also sent, "
                f"as {', '.join(info['session_codes_sent'])}.")
        head.append(f"Whole session: the AI used {info['session_used']:,} of the {info['distinct']:,} masked values "
                    f"across {info['session_messages']} messages. {sent}")
    rows = []
    for a in info["answers"]:
        sent = "none" if not a["codes_sent"] else f"{a['instances']} instance(s): {', '.join(a['codes_sent'])}"
        rows.append((f"Question {a['n']}", f"{a['used']:,} of {a['total']:,}", str(a["messages"]), sent))
    return head, rows

CSS = """
body{font-family:Segoe UI,Arial,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1b1f24;line-height:1.5}
h1{font-size:1.6rem;margin-bottom:.2rem} .meta{color:#555;font-size:.9rem;margin-bottom:1.5rem}
.q{border-top:2px solid #0044ff;margin-top:2rem;padding-top:1rem}
.q h2{font-size:1.15rem;margin:.2rem 0 .8rem}
.n{color:#0044ff;font-weight:700}
.headline{font-size:1.05rem;font-weight:600;margin:.6rem 0}
img{max-width:100%;border:1px solid #ddd;border-radius:6px;margin:.6rem 0}
ul{margin:.4rem 0 .6rem 1.2rem;padding:0} p{margin:.4rem 0;white-space:pre-wrap}
.tools{background:#f5f7fa;border:1px solid #dde3ea;border-radius:6px;padding:.6rem 1rem;margin-top:1rem}
.tools h3{font-size:.95rem;margin:.2rem 0}
.tool{margin:.8rem 0;border-top:1px solid #dde3ea;padding-top:.5rem}
pre{background:#fff;border:1px solid #dde3ea;padding:.6rem;overflow-x:auto;font-size:.8rem;white-space:pre-wrap}
.sql{border-left:4px solid #0044ff}
.privacy{background:#f0f6ff;border:1px solid #c9dcff;border-radius:6px;padding:.7rem 1rem;margin:1rem 0}
.privacy h3{font-size:.95rem;margin:.1rem 0 .4rem}
.privacy table{border-collapse:collapse;margin:.6rem 0 .2rem;font-size:.85rem;width:100%}
.privacy th,.privacy td{border:1px solid #c9dcff;padding:.25rem .5rem;text-align:left}
.foot{margin-top:2.5rem;border-top:1px solid #ccc;padding-top:.8rem;color:#555;font-size:.85rem}
@media print{body{margin:0}.q{page-break-inside:avoid}}
"""


def _inline(text):
    """Escape text, then turn **bold** into <strong>. Nothing else from the answer is treated as HTML."""
    safe = html.escape(text, quote=True)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)


def answer_to_html(answer):
    """Render an answer word for word: the first paragraph as the headline, bullet lines as a list."""
    paragraphs, bullets, out, first = [], [], [], True

    def flush_bullets():
        if bullets:
            out.append("<ul>" + "".join(f"<li>{_inline(b)}</li>" for b in bullets) + "</ul>")
            bullets.clear()

    for line in answer.strip().splitlines():
        stripped = line.strip()
        if re.match(r"^[-*\u2022]\s+", stripped):
            bullets.append(re.sub(r"^[-*\u2022]\s+", "", stripped))
        elif stripped:
            flush_bullets()
            css = ' class="headline"' if first else ""
            out.append(f"<p{css}>{_inline(stripped)}</p>")
            first = False
        else:
            flush_bullets()
    flush_bullets()
    return "\n".join(out)


def _tools_html(tools):
    if not tools:
        return '<div class="tools"><h3>Tools used</h3><p>No tools were called for this answer.</p></div>'
    parts = ['<div class="tools"><h3>Tools used</h3>']
    for t in tools:
        inputs = {k: v for k, v in t["inputs"].items()}
        parts.append(f'<div class="tool"><strong>{html.escape(t["tool"])}</strong>')
        if t["tool"] == "run_sql" and "query" in inputs:
            parts.append("<p>SQL that was run:</p>")
            parts.append(f'<pre class="sql">{html.escape(str(inputs.pop("query")))}</pre>')
        if inputs:
            shown = "\n".join(f"{k}: {v}" for k, v in inputs.items())
            parts.append(f"<p>Inputs:</p><pre>{html.escape(shown)}</pre>")
        parts.append(f"<p>Result:</p><pre>{html.escape(t['result'])}</pre></div>")
    parts.append("</div>")
    return "".join(parts)


def build_html(history, layout, source_label="Uploaded CSV file", privacy=None):
    """Return the whole page as one string. history is st.session_state["history"]. privacy is the dict from
    privacy.export_summary (or None): the Executive Brief shows only the estimated percentage, the Full Audit Deck
    adds the detail and a check for every answer."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    audit = layout == "Full Audit Deck"
    when = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    n = len(history)
    body = [
        "<h1>AI Data Analyst: session report</h1>",
        f'<div class="meta">{html.escape(layout)} &middot; {n} question{"s" if n != 1 else ""} '
        f"&middot; Data: {html.escape(source_label)} &middot; Generated {when}</div>",
    ]
    if audit:
        head, rows = privacy_audit_lines(privacy)
        box = ['<div class="privacy"><h3>Privacy</h3>'] + [f"<p>{html.escape(line)}</p>" for line in head]
        if rows:
            box.append("<table><tr><th>Answer</th><th>Masked values the AI used</th><th>Messages searched</th>"
                       "<th>Real values sent</th></tr>"
                       + "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)
                       + "</table>")
        box.append("</div>")
        body.append("".join(box))
    elif privacy_headline(privacy):
        body.append(f'<div class="privacy"><p>{html.escape(privacy_headline(privacy))}</p></div>')
    if not n:
        body.append("<p>No questions were asked in this session.</p>")
    for i, item in enumerate(history, start=1):
        body.append(f'<section class="q"><div class="n">Question {i}</div>')
        body.append(f"<h2>{html.escape(item['question'])}</h2>")
        for png in item.get("pngs", []):
            b64 = base64.b64encode(png).decode("ascii")
            body.append(f'<img alt="Chart for question {i}" src="data:image/png;base64,{b64}">')
        body.append(answer_to_html(item["answer"]))
        if audit:
            body.append(_tools_html(item.get("tools", [])))
        body.append("</section>")
    body.append(
        '<div class="foot">Demo project. Figures were calculated with pandas by the tools; the answers are the '
        "agent's own words, quoted as written. Anything the agent labels as judgement is its opinion, not a "
        "calculation. Check anything important yourself.</div>"
    )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>AI Data Analyst: session report</title><style>{CSS}</style></head><body>"
        + "\n".join(body) + "</body></html>"
    )