"""Python port of the Sanitizepayload Office Script masker (maskText and its token bookkeeping).

It is a FAITHFUL port: same tiers, same regular expressions, same token format, same quirks. It was
checked against the original TypeScript running in Node, cell by cell (see test_sanitize_port.py).
Do not "improve" it here without re-running that test: improvements belong in a separate, named change.

Tiers (as in the original):
  1A emails        1B numeric dates (d/m/yyyy, yyyy-mm-dd)       1C/1D any run of 6+ digits (phone or id)
  1E a name after a label (Student, Caller, Applicant, Name, Advisor)
  2/3 capitalised multi-word sequences, and any single word found in the name dictionary

Tokens look like [NAME_0001]; the same original text always gets the same token within one masker
object, and reverse_map says what each token stands for (keep it in memory only, never send it to the AI).

Lists: plain text files, one entry per line (build them once from the Excel sheets with build_lists.py):
  allow_list.txt   words that must never be masked
  first_names.txt  column A of Name_Dictionary, in sheet order
  last_names.txt   column B of Name_Dictionary
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT_NAME_ROWS = 4999     # the Excel script reads Name_Dictionary!A2:A5000, which is 4,999 rows of column A

BUILT_IN_SAFE = [          # Monash-specific terms were removed on 29 Dec (your decision); only weekdays and months remain
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "this", "year", "last",
]

# JavaScript's \s: these exact characters. Python's \s differs, so it is spelled out.
_WSC = "\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_S = "[" + _WSC + "]"
_WS_CHARS = "\t\n\v\f\r \u00a0\u1680\u2028\u2029\u202f\u205f\u3000\ufeff" + "".join(chr(c) for c in range(0x2000, 0x200B))

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", re.ASCII)
_DATE = re.compile(r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-](?:19|20)\d{2}|(?:19|20)\d{2}[/\-]\d{1,2}[/\-]\d{1,2})\b", re.ASCII)
_NUM = re.compile(r"(?:\+" + _S + r"*)?(?:\(?\d+\)?[" + _WSC + r".\-]*){2,}|\b\d{6,}\b", re.ASCII)
_LABELLED = re.compile(r"\b(?:Student|Caller|Applicant|Name|Advisor)" + _S + r"*:?" + _S
                       + r"+([A-Z][a-z]{1,20}(?:" + _S + r"+[A-Z][a-z]{1,20}){1,2})\b", re.ASCII)
_MULTI = re.compile(r"\b([A-Z][a-z]{1,20}(?:" + _S + r"+[A-Z][a-z]{1,20}){1,3})\b", re.ASCII)
_SINGLE = re.compile(r"\b([A-Za-z]{2,20})\b", re.ASCII)
_MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|"
           "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec")
# NOT in the original script: dates written out, e.g. "22 August 1964", "22nd Aug 1964", "August 22, 1964"
_LONG_DATE = re.compile(r"\b(?:\d{1,2}(?:st|nd|rd|th)?" + _S + r"+(?:" + _MONTHS + r")\.?,?" + _S + r"+(?:19|20)\d{2}"
                        r"|(?:" + _MONTHS + r")\.?" + _S + r"+\d{1,2}(?:st|nd|rd|th)?,?" + _S + r"+(?:19|20)\d{2})\b",
                        re.ASCII | re.IGNORECASE)
_PHONE_SEP = re.compile(r"[" + _WSC + r".\-()]")
_TOKEN = re.compile(r"\[(?:EMAIL|PHONE|IDNUM|DOB|NAME)_\d{4,}\]")


def _trim(s):
    return s.strip(_WS_CHARS)


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_lists(folder=HERE, mode="script"):
    """mode 'script' = exactly what the Excel script sees (first 4,999 first names, no surnames);
    mode 'full' = every first name and surname in the sheet."""
    allow = read_lines(os.path.join(folder, "allow_list.txt"))
    first = read_lines(os.path.join(folder, "first_names.txt"))
    if mode == "script":
        names = first[:SCRIPT_NAME_ROWS]
    elif mode == "full":
        names = first + read_lines(os.path.join(folder, "last_names.txt"))
    else:
        raise ValueError("mode must be 'script' or 'full'")
    return allow, names


class SanitizeMasker:
    def __init__(self, allow=(), names=(), extra_dates=False):
        self.extra_dates = extra_dates      # False = exactly the original script; True adds written-out dates
        self.allow = {a.strip().lower() for a in allow if a.strip()} | set(BUILT_IN_SAFE)
        self.names = {n.strip().lower() for n in names if n.strip()}
        self.original_to_token = {}
        self.reverse_map = {}
        self.counters = {"EMAIL": 0, "PHONE": 0, "IDNUM": 0, "DOB": 0, "NAME": 0}
        self.tier_counts = {1: 0, 2: 0, 3: 0}

    def _token(self, raw, prefix, tier):
        clean = _trim(raw)
        key = prefix + "::" + clean.lower()
        if key in self.original_to_token:
            return self.original_to_token[key]
        self.counters[prefix] += 1
        token = "[%s_%s]" % (prefix, str(self.counters[prefix]).rjust(4, "0"))
        self.original_to_token[key] = token
        self.reverse_map[token] = clean
        self.tier_counts[tier] += 1
        return token

    def mask(self, text):
        """Return (masked_text, number_of_items_masked), like the original maskText."""
        if not text:
            return "", 0
        count = [0]
        allow, names = self.allow, self.names

        def emails(m):
            s = m.group(0)
            if s.lower() in allow:
                return s
            count[0] += 1
            return self._token(s, "EMAIL", 1)

        def dates(m):
            count[0] += 1
            return self._token(m.group(0), "DOB", 1)

        def numbers(m):
            s = m.group(0)
            trimmed = _trim(s)
            digits = re.sub(r"[^0-9]", "", trimmed)
            if len(digits) < 6:
                return s
            if trimmed.lower() in allow or digits in allow:
                return s
            phone_like = (re.match(r"[+(]", trimmed) is not None
                          or _PHONE_SEP.search(trimmed) is not None
                          or digits.startswith("0"))
            count[0] += 1
            return self._token(trimmed, "PHONE" if phone_like else "IDNUM", 1)

        def labelled(m):
            full, name = m.group(0), m.group(1)
            if all(w.lower() in allow for w in re.split(_S + "+", name)):
                return full
            count[0] += 1
            tok = self._token(name, "NAME", 1)
            return full.replace(name, tok, 1)

        def multi(m):
            s = m.group(0)
            words = re.split(_S + "+", s)
            if all(w.lower() in allow for w in words):
                return s
            in_dict = any(w.lower() in names for w in words)
            count[0] += 1
            return self._token(s, "NAME", 2 if in_dict else 3)

        def single(m):
            s = m.group(0)
            low = s.lower()
            if low in allow:
                return s
            if low in names:
                count[0] += 1
                return self._token(s, "NAME", 2)
            return s

        t = _EMAIL.sub(emails, text)
        t = _DATE.sub(dates, t)
        if self.extra_dates:
            t = _LONG_DATE.sub(dates, t)
        t = _NUM.sub(numbers, t)
        t = _LABELLED.sub(labelled, t)
        t = _MULTI.sub(multi, t)
        t = _SINGLE.sub(single, t)
        return t, count[0]

    def mask_text(self, text):
        return self.mask(text)[0]

    def restore(self, text):
        """Put the original values back into text that contains tokens (used on the agent's answer)."""
        return _TOKEN.sub(lambda m: self.reverse_map.get(m.group(0), m.group(0)), text)


_default = {}


def get_masker(mode="script", extra_dates=False):
    """One shared masker per setting, built from the list files next to this script."""
    key = (mode, extra_dates)
    if key not in _default:
        allow, names = load_lists(HERE, mode)
        _default[key] = SanitizeMasker(allow, names, extra_dates)
    return _default[key]


def mask_text(text):
    """The masker exactly as the Excel script behaves (first 4,999 first names only)."""
    return get_masker("script").mask_text(text)


def mask_text_full(text):
    """Same logic, but with every first name and surname in the dictionary."""
    return get_masker("full").mask_text(text)


def mask_text_v2(text):
    """Your script's logic plus written-out dates ("22 August 1964"), nothing else changed."""
    return get_masker("script", extra_dates=True).mask_text(text)