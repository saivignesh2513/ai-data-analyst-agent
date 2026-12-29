"""Free tests (no API calls) for the masker test file and the scoring script.

Run:  python test_masker_eval.py
These check the TESTING TOOLS, so a bad score can never be blamed on a broken scorer.
"""
import hashlib
import os
import subprocess
import sys
import tempfile

import masker_eval as ev

HERE = os.path.dirname(os.path.abspath(__file__))
rows, labels = ev.load()


def check_data_file():
    assert len(rows) == 200, len(rows)
    personal = [x for x in labels if x["personal"]]
    traps = [x for x in labels if not x["personal"]]
    assert len(personal) == 1003 and len(traps) == 836, (len(personal), len(traps))
    # every label points at exactly the text it claims, in the cell it names
    for x in labels:
        cell = rows[x["row"] - 1][x["column"]]
        assert cell[x["start"]:x["end"]] == x["text"], x
    # every row has all four personal columns filled, and every type is present
    for r in rows:
        for col in ("customer_name", "email", "phone", "date_of_birth"):
            assert r[col].strip(), (r["row"], col)
    assert {x["type"] for x in personal} == set(ev.TYPES)
    # the data is fake: every email is on a reserved example domain
    assert all(r["email"].split("@")[1].startswith("example.") for r in rows)
    print("PASS data file: 200 rows, 1003 personal items, 836 look-alikes, every label sits where it says, all fake")


def check_reproducible():
    """The generator must give identical files every run. It writes to temporary folders, so your own
    test file is never touched (a different version of Faker could otherwise change it)."""
    def md5(path):
        return hashlib.md5(open(path, "rb").read()).hexdigest()
    sums = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, os.path.join(HERE, "masker_testdata.py"), "--out", tmp],
                           check=True, capture_output=True)
            sums.append((md5(os.path.join(tmp, "masker_test_200.csv")),
                         md5(os.path.join(tmp, "masker_test_labels.json"))))
    assert sums[0] == sums[1], "the generator is not reproducible"
    print("PASS reproducible: the generator gives identical files on every run (and leaves your file alone)")


def check_sanity_maskers():
    t = ev.totals(ev.score(ev.mask_none, rows, labels))
    assert t["caught"] == 0 and t["missed"] == 1003 and t["falsely_masked"] == 0, t
    t = ev.totals(ev.score(ev.mask_all, rows, labels))
    assert t["caught"] == 1003 and t["missed"] == 0 and t["falsely_masked"] == 836, t
    print("PASS scorer sanity: hiding nothing scores 0 of 1003 and 0 false; hiding everything scores 1003 and 836 false")


def check_partial_names_and_modes():
    # a masker that hides only each name's FIRST word must be scored 'partly', never 'caught'
    names = {r["customer_name"] for r in rows}

    def hide_first_word(text):
        if text in names:
            parts = text.split(" ")
            return "[X] " + " ".join(parts[1:])
        return text
    res = ev.score(hide_first_word, rows, labels, columns=["customer_name"])
    n = res["personal"]["NAME"]
    # customer_name cells are 200 of the 307 name items; with a title ("Dr. Janice Davis") the first word is
    # the title, so the whole real name is still visible: those count as missed, the rest as partly
    assert n["caught"] == 0, n
    assert n["partly"] > 0 and n["missed"] > 0, n
    # column mode: masking only some columns must leave look-alikes in other columns untouched
    res = ev.score(ev.mask_all, rows, labels, columns=["email"])
    t = ev.totals(res)
    assert t["falsely_masked"] == 0, t
    # 200 emails sit in the email column; the other 35 are written inside notes, which was not masked
    assert res["personal"]["EMAIL"]["caught"] == 200 and res["personal"]["NAME"]["caught"] == 0
    print("PASS scorer rules: a half-hidden name is 'partly', and masking by column leaves other columns alone")


def check_phone_formats():
    lab = {"type": "PHONE", "text": "+61 412 345 678"}
    assert ev.judge_personal(lab, "call 0412345678 now") == "missed"      # same number, other format
    assert ev.judge_personal(lab, "call [PHONE] now") == "caught"
    # an unrelated number that only shares the last three digits is NOT the phone number
    assert ev.judge_personal(lab, "ref 999999678") == "caught"
    lab = {"type": "EMAIL", "text": "kchavez@example.com"}
    assert ev.judge_personal(lab, "write to kchavez@x.org") == "missed"   # local part still visible
    print("PASS scorer rules: a phone number in a different format still counts as visible; so does a leftover email name")


def check_command_line():
    out = subprocess.run([sys.executable, os.path.join(HERE, "masker_eval.py"), "--masker", "regex",
                          "--columns", "customer_name,email,phone,date_of_birth,notes"],
                         capture_output=True, text=True, cwd=HERE)
    assert out.returncode == 0, out.stderr
    assert "caught 696 of 1003" in out.stdout and "falsely masked 0 of 836" in out.stdout, out.stdout
    print("PASS command line: regex masker by column gives 696 of 1003 caught and 0 of 836 false")


if __name__ == "__main__":
    check_data_file()
    check_reproducible()
    check_sanity_maskers()
    check_partial_names_and_modes()
    check_phone_formats()
    check_command_line()
    print("ALL PASS")