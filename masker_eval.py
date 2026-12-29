"""Score a privacy masker on the labelled fake test file.

A masker here is any function that takes the text of ONE cell and returns the masked text.
This script feeds it every cell of masker_test_200.csv and checks the result against
masker_test_labels.json:

  caught          a personal item that no longer appears in the masked cell
  partly leaked   a name where only some words were hidden (a first name or surname is still there)
  missed          a personal item still fully visible
  falsely masked  something that only LOOKS personal (a product like "Jordan Running Shoes",
                  a 10-digit order number, an order date, "April") that the masker hid

Run:
  python masker_eval.py --masker none          # sanity check: hides nothing
  python masker_eval.py --masker all           # sanity check: hides everything
  python masker_eval.py --masker regex         # simple patterns only (no names)
  python masker_eval.py --masker presidio      # Microsoft Presidio (needs presidio and spaCy)
  python masker_eval.py --masker sanitize      # your Sanitizepayload script, as written (4,999 first names)
  python masker_eval.py --masker sanitize-full # same logic with every first name and surname
  python masker_eval.py --masker sanitize-v2   # your script plus written-out dates such as 22 August 1964
  python masker_eval.py --masker mymasker:mask_text   # your own: file mymasker.py, function mask_text
Add --columns customer_name,email,phone,date_of_birth,notes to mask only the columns a person marked
as personal (how the app will work). Without it every column is masked, which is the harshest test.
Always say which mode a number came from.
Add --show 10 to list the first 10 misses and false masks.
Everything is fake data. The numbers you quote must come from YOUR run of this script.
"""
import argparse
import csv
import importlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TITLES = {"dr", "mr", "mrs", "ms", "miss", "prof", "mx", "sir",
          "jr", "sr", "ii", "iii", "iv", "dds", "dvm", "md", "phd", "esq"}   # titles and suffixes are not names
TYPES = ("NAME", "EMAIL", "PHONE", "DOB")


# ---------- load the test files ----------
def load(folder=HERE):
    with open(os.path.join(folder, "masker_test_200.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(folder, "masker_test_labels.json"), encoding="utf-8") as f:
        labels = json.load(f)
    return rows, labels


# ---------- how a label is judged ----------
def _name_words(text):
    words = [w.strip(".,") for w in text.split()]
    return [w for w in words if len(w) >= 3 and w.lower() not in TITLES]


def _present(piece, masked):
    return re.search(r"(?<!\w)" + re.escape(piece) + r"(?!\w)", masked) is not None


def judge_personal(label, masked):
    """Return 'caught', 'partly' or 'missed' for one personal item in one masked cell."""
    kind, text = label["type"], label["text"]
    if kind == "NAME":
        words = _name_words(text)
        left = [w for w in words if _present(w, masked)]
        if not left:
            return "caught"
        return "missed" if len(left) == len(words) else "partly"
    if kind == "EMAIL":
        return "missed" if text.split("@")[0] in masked else "caught"
    if kind == "PHONE":
        digits = re.sub(r"\D", "", text)[-8:]
        return "missed" if digits in re.sub(r"\D", "", masked) else "caught"
    return "missed" if text in masked else "caught"          # DOB


def judge_trap(label, masked):
    """A look-alike must survive unchanged."""
    return "kept" if label["text"] in masked else "falsely_masked"


# ---------- scoring ----------
def score(mask, rows, labels, columns=None):
    """columns=None masks every cell; a list masks only those columns (the real design: mask by column)."""
    cache = {}

    def masked_cell(row, column):
        key = (row, column)
        if key not in cache:
            cell = rows[row - 1][column]
            cache[key] = cell if (columns is not None and column not in columns) else mask(cell)
        return cache[key]

    result = {t: {"total": 0, "caught": 0, "partly": 0, "missed": 0} for t in TYPES}
    traps = {"total": 0, "falsely_masked": 0}
    problems = []
    for lab in labels:
        masked = masked_cell(lab["row"], lab["column"])
        if lab["personal"]:
            verdict = judge_personal(lab, masked)
            result[lab["type"]]["total"] += 1
            result[lab["type"]][verdict] += 1
            if verdict != "caught":
                problems.append((verdict, lab, masked))
        else:
            traps["total"] += 1
            if judge_trap(lab, masked) == "falsely_masked":
                traps["falsely_masked"] += 1
                problems.append(("falsely_masked", lab, masked))
    return {"personal": result, "traps": traps, "problems": problems}


def totals(res):
    p = res["personal"]
    total = sum(p[t]["total"] for t in TYPES)
    return {"personal_total": total,
            "caught": sum(p[t]["caught"] for t in TYPES),
            "partly": sum(p[t]["partly"] for t in TYPES),
            "missed": sum(p[t]["missed"] for t in TYPES),
            "traps_total": res["traps"]["total"],
            "falsely_masked": res["traps"]["falsely_masked"]}


def report(res, show=0):
    p, t = res["personal"], totals(res)
    print("%-8s %6s %8s %8s %8s" % ("type", "items", "caught", "partly", "missed"))
    for k in TYPES:
        print("%-8s %6d %8d %8d %8d" % (k, p[k]["total"], p[k]["caught"], p[k]["partly"], p[k]["missed"]))
    print("-" * 42)
    print("%-8s %6d %8d %8d %8d" % ("ALL", t["personal_total"], t["caught"], t["partly"], t["missed"]))
    print()
    print("caught %d of %d personal items (%.1f%%)" % (t["caught"], t["personal_total"],
                                                      100.0 * t["caught"] / t["personal_total"]))
    print("falsely masked %d of %d look-alikes (%.1f%%)" % (t["falsely_masked"], t["traps_total"],
                                                            100.0 * t["falsely_masked"] / t["traps_total"]))
    for verdict, lab, masked in res["problems"][:show]:
        print("  %-14s row %-3d %-13s %-6s text=%r  masked cell=%r"
              % (verdict, lab["row"], lab["column"], lab["type"], lab["text"], masked))


# ---------- the maskers we can test ----------
def mask_none(text):
    return text


def mask_all(text):
    return "[MASKED]"


EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"(?<![\w/])(?:\+61\s?|\(?0)\d[\d\s()-]{7,13}\d(?!\w)")
DOB_RE = re.compile(r"\b(?:\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2} [A-Z][a-z]+ \d{4})\b")


def mask_regex(text):
    """Simple patterns only. It has no idea about names, and a date of birth looks like any date."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return DOB_RE.sub("[DATE]", text)


def mask_presidio_factory():
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_anonymizer import AnonymizerEngine

    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]})
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    anonymizer = AnonymizerEngine()
    entities = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "DATE_TIME"]

    def mask(text):
        found = analyzer.analyze(text=text, entities=entities, language="en")
        return anonymizer.anonymize(text=text, analyzer_results=found).text
    return mask


def get_masker(name):
    if name == "none":
        return mask_none
    if name == "all":
        return mask_all
    if name == "regex":
        return mask_regex
    if name == "presidio":
        return mask_presidio_factory()
    if name in ("sanitize", "sanitize-full", "sanitize-v2"):   # the Python port of your Sanitizepayload script
        import sanitize_mask
        return {"sanitize": sanitize_mask.mask_text, "sanitize-full": sanitize_mask.mask_text_full,
                "sanitize-v2": sanitize_mask.mask_text_v2}[name]
    if ":" in name:                                  # your own: module:function
        module, func = name.split(":", 1)
        sys.path.insert(0, os.getcwd())
        return getattr(importlib.import_module(module), func)
    raise SystemExit("unknown masker %r" % name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masker", required=True)
    ap.add_argument("--columns", help="mask only these comma-separated columns, e.g. "
                    "customer_name,email,phone,date_of_birth,notes (mask by column, as the app will)")
    ap.add_argument("--show", type=int, default=0, help="list this many misses and false masks")
    ap.add_argument("--json", help="also save the counts to this file")
    args = ap.parse_args()
    rows, labels = load()
    columns = args.columns.split(",") if args.columns else None
    res = score(get_masker(args.masker), rows, labels, columns)
    print("masker: %s   columns masked: %s\n" % (args.masker, args.columns or "every column"))
    report(res, args.show)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"masker": args.masker, "personal": res["personal"],
                       "traps": res["traps"], "totals": totals(res)}, f, indent=1)


if __name__ == "__main__":
    main()