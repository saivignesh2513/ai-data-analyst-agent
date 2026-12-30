"""Free test: what the two exports say about privacy. No AI, no network, fake data only. Run: python test_privacy_export.py

Rules being tested: the Executive Brief carries only the estimated percentage; the Full Audit Deck carries the
percentage, the detail behind it and a check for every answer; neither file ever contains an original value."""
import io
import re

import pandas as pd
from pptx import Presentation

import privacy
from export_deck import build_html
from export_pptx import build_pptx

ORIGINALS = ["Alicia", "Marlowe", "Okafor", "alicia.marlowe", "b.okafor", "412345678"]


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    return ok


def pptx_text(data):
    prs = Presentation(io.BytesIO(data))
    return "\n".join("\n".join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame) for s in prs.slides)


def main():
    df = pd.DataFrame({"customer_name": ["Alicia Marlowe", "Brent Okafor"], "email": ["alicia.marlowe@example.com", "b.okafor@example.org"],
                       "mobile": [412345678, 498765432]})
    san = privacy.sanitise(df, ["customer_name", "email", "mobile"])
    san.coverage = {"masked": 6, "leftovers": 2, "coverage": 0.75, "checked": 6, "distinct": 6, "sampled": False, "by_type": {}, "examples": []}
    name_code = san.df["customer_name"][0]
    san.messages_sent, san.tokens_used, san.leaked, san.leak_instances = 3, {name_code}, ["Alicia Marlowe"], 2
    total = len(san.masker.reverse_map)
    history = [
        {"question": "Q one", "answer": "Headline one.", "tools": [], "pngs": [],
         "leak": {"found": [], "checked": total, "messages": 1, "instances": 0, "used": [name_code], "total": total}},
        {"question": "Q two", "answer": "Headline two.", "tools": [], "pngs": [],
         "leak": {"found": ["Alicia Marlowe"], "checked": total, "messages": 2, "instances": 2, "used": [name_code], "total": total}},
    ]
    info = privacy.export_summary(san, history)
    res = []
    res.append(check("the summary has the percentage and a row per answer", info["coverage_pct"] == 75.0 and len(info["answers"]) == 2))
    res.append(check("a real value that was sent is reported by its code, never by its text", info["answers"][1]["codes_sent"] == [name_code]
                     and "Alicia" not in repr(info)))

    exec_html = build_html(history, "Executive Brief", "Uploaded CSV file", privacy=info)
    audit_html = build_html(history, "Full Audit Deck", "Uploaded CSV file", privacy=info)
    res.append(check("Executive Brief (html): only the percentage",
                     "Estimated coverage: 75.0%" in exec_html and "Masked values the AI used" not in exec_html
                     and "Items masked" not in exec_html and "Columns masked" not in exec_html))
    res.append(check("Full Audit Deck (html): percentage, detail and a row for every answer",
                     "Estimated coverage: 75.0%" in audit_html and "Items masked: 6" in audit_html and "Columns masked: customer_name, email, mobile" in audit_html
                     and "Masked values the AI used" in audit_html and "<td>Question 1</td>" in audit_html and "<td>Question 2</td>" in audit_html))
    res.append(check("Full Audit Deck (html): the real value that was sent shows as its code", f"2 instance(s): {name_code}" in audit_html and "<td>none</td>" in audit_html))

    exec_pptx = pptx_text(build_pptx(history, "Executive Brief", "Uploaded CSV file", privacy=info))
    audit_pptx = pptx_text(build_pptx(history, "Full Audit Deck", "Uploaded CSV file", privacy=info))
    res.append(check("Executive Brief (pptx): only the percentage",
                     "Estimated coverage: 75.0%" in exec_pptx and "Check for every answer" not in exec_pptx and "Items masked" not in exec_pptx))
    res.append(check("Full Audit Deck (pptx): a Privacy slide with the percentage, detail and a line for every answer",
                     "Estimated coverage: 75.0%" in audit_pptx and "Items masked: 6" in audit_pptx and "Check for every answer" in audit_pptx
                     and "Question 1:" in audit_pptx and "Question 2:" in audit_pptx and name_code in audit_pptx))

    everything = exec_html + audit_html + exec_pptx + audit_pptx
    leaks = [o for o in ORIGINALS if o.lower() in everything.lower()]
    res.append(check("no original name, email or phone is in any export " + str(leaks), not leaks))

    # no masking at all
    res.append(check("nothing masked: the Executive Brief says nothing about privacy, the audit says no columns were masked",
                     "Privacy:" not in build_html(history, "Executive Brief") and "no columns were masked" in build_html(history, "Full Audit Deck")
                     and "no columns were masked" in pptx_text(build_pptx(history, "Full Audit Deck"))))
    # Presidio unavailable: no made-up percentage
    san.coverage = None
    info2 = privacy.export_summary(san, history)
    ex2 = build_html(history, "Executive Brief", privacy=info2)
    au2 = build_html(history, "Full Audit Deck", privacy=info2)
    res.append(check("without Presidio there is no percentage, only the statement that columns were masked",
                     "%" not in re.search(r'<div class="privacy">(.*?)</div>', ex2).group(1) and "personal columns were masked" in ex2 and "not available" in au2))
    print("ALL PASS" if all(res) else "SOME FAILED")
    raise SystemExit(0 if all(res) else 1)


main()