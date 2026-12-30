"""Privacy layer: mask the columns the user picks, keep the token map in memory, put names back on request.

Pure functions (no Streamlit) so they can be tested for free. The masker is sanitize_mask.py.
The original values live only in Sanitised.masker.reverse_map, in memory. They are never written to a file,
the session record or an export.
"""
import copy
import functools
import os
import random
import re
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

import sanitize_mask

HERE = os.path.dirname(os.path.abspath(__file__))

# Column names that look personal. Used only to SUGGEST; nothing is ticked for the user.
PERSONAL_HINTS = re.compile(
    r"name|email|e-mail|phone|mobile|\bmob\b|\btel\b|contact|\bdob\b|birth|address|surname|first_?name|last_?name|"
    r"customer|client|person|employee|patient|student|caller|notes?|comment", re.I)

TYPES = ("NAME", "EMAIL", "PHONE", "DOB", "IDNUM")


def suggest_columns(df):
    """Columns whose NAMES look personal. A hint only: the user decides."""
    return [c for c in df.columns if PERSONAL_HINTS.search(str(c))]


def _lists():
    """(allow, names, loaded). If the list files are missing the masker still catches emails, phones, dates and
    labelled names, but not names found only through the dictionary; the caller is told via `lists_loaded`."""
    try:
        allow, names = sanitize_mask.load_lists(HERE, "script")
        return allow, names, True
    except OSError:
        return [], [], False


@dataclass
class Sanitised:
    df: pd.DataFrame                      # the masked copy: what the AI and the tools get
    columns: list                         # columns that were masked
    masker: object                        # holds reverse_map; keep in memory only
    items: dict = field(default_factory=dict)         # occurrences masked, by type
    by_column: dict = field(default_factory=dict)     # occurrences masked, by column
    unique_values: int = 0                # distinct original values replaced by a token
    lists_loaded: bool = True
    unpicked_words: set = field(default_factory=set)   # words that appear in columns that were NOT masked
    coverage: dict = None                              # Presidio's independent estimate, filled when Sanitize is clicked
    messages_sent: int = 0                             # requests sent to the AI since Sanitize
    leaked: list = field(default_factory=list)         # original values found in anything sent (the exact check)
    leak_instances: int = 0                            # how many times they were found, in total
    tokens_used: set = field(default_factory=set)      # masked codes the AI has actually been given, over the session

    @property
    def total_items(self):
        return sum(self.items.values())

    def mask_question(self, text):
        """Put a user's question through the SAME codes as the data: every value that was masked in the data is
        replaced by its code when the user types it. Nothing else is touched, so a product such as "Standing Desk",
        a region or a number such as 100000 reaches the AI exactly as typed. A single word that also appears in a
        column that was NOT masked (the first name Jordan inside the product "Jordan Running Shoes") is left alone,
        because replacing it would break questions about that column."""
        for code, original in sorted(self.masker.reverse_map.items(), key=lambda kv: -len(kv[1])):
            if len(original.strip()) < 3:
                continue
            if " " not in original.strip() and original.strip().lower() in self.unpicked_words:
                continue
            text = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(original) + r"(?![A-Za-z0-9_])", code, text, flags=re.I)
        return text

    def restore(self, text):
        """Tokens back to the original values, for showing on screen only."""
        return self.masker.restore(text)


def sanitise(df, columns):
    """Return a Sanitised copy of df with the given columns masked. df itself is never changed."""
    columns = [c for c in columns if c in df.columns]
    allow, names, loaded = _lists()
    masker = sanitize_mask.SanitizeMasker(allow, names, extra_dates=True)
    out = df.copy()
    by_column = {}
    for col in columns:
        series = out[col]
        counts = series.map(lambda v: None if pd.isna(v) else str(v)).value_counts(sort=False)
        cache, col_items = {}, 0
        for raw, freq in counts.items():
            masked, n = masker.mask(raw)
            cache[raw] = masked
            col_items += n * freq
        out[col] = series.map(lambda v: v if pd.isna(v) else cache[str(v)])
        by_column[col] = col_items
    # exact per-type occurrence counts, taken from the masked text itself (tokens are unambiguous)
    items = {t: 0 for t in TYPES}
    for col in columns:
        text = out[col].dropna().astype(str)
        for t in TYPES:
            items[t] += int(text.str.count(r"\[%s_\d{4,}\]" % t).sum())
    unpicked = [c for c in df.columns if c not in columns and not pd.api.types.is_numeric_dtype(df[c])]
    words = set()
    for c in unpicked:
        words |= set(re.findall(r"[a-z0-9_]+", " ".join(df[c].dropna().astype(str).unique()).lower()))
    return Sanitised(df=out, columns=columns, masker=masker, items=items, by_column=by_column,
                     unique_values=len(masker.reverse_map), lists_loaded=loaded, unpicked_words=words)


def restore_figure(fig, restore):
    """A COPY of a chart with tokens in its titles, labels, legends and axis tick labels turned back into the
    original values. The stored chart (and the PNG kept for export) stays masked. If anything goes wrong the caller
    gets the masked chart back, never a half-restored one."""
    import matplotlib.text
    from matplotlib.ticker import FuncFormatter
    try:
        clone = copy.deepcopy(fig)
        for text in clone.findobj(matplotlib.text.Text):
            value = text.get_text()
            if value:
                text.set_text(restore(value))
        for ax in clone.axes:
            for axis in (ax.xaxis, ax.yaxis):
                old = axis.get_major_formatter()
                axis.set_major_formatter(FuncFormatter(lambda v, pos, old=old: restore(old(v, pos))))
        return clone
    except Exception:
        return fig


_TOKEN_IN_TEXT = re.compile(r"\[((?:EMAIL|PHONE|IDNUM|DOB|NAME)_\d{4,})\]")


def escape_tokens(text):
    """Tokens like [NAME_0067] are written so Markdown shows them literally. Without this, "[NAME_0067]: 7,190"
    reads as a link definition and the whole line vanishes, and a lone token turns into a blue link."""
    return _TOKEN_IN_TEXT.sub(lambda m: "\\[" + m.group(1).replace("_", "\\_") + "\\]", text)


# ---------------------------------------------------------------------------------------------------------------
# Trust numbers. Two different things, never mixed up:
#   coverage_estimate: an ESTIMATE. Presidio, a second and independent detector, reads the masked copy and anything
#                      it still flags is a possible leftover. It has false alarms ("Gift" as a person) and misses.
#   leak_check:        EXACT. After each question, look for any original value that was masked inside the messages
#                      that were really sent to the AI.
# ---------------------------------------------------------------------------------------------------------------
TOKEN_RE = re.compile(r"\[(?:EMAIL|PHONE|IDNUM|DOB|NAME)_\d{4,}\]")
PRESIDIO_ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "DATE_TIME"]


@functools.lru_cache(maxsize=1)
def _analyzer():
    """Presidio with the small English model, loaded once per process (about 110 MB). None if it is not installed."""
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        nlp = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]}).create_engine()
        return AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    except Exception:
        return None


def coverage_estimate(san, max_cells=2000, seed=2027, analyzer=None):
    """Estimated share of personal items that the masking caught, checked by Presidio on the MASKED copy.

    coverage = masked / (masked + possible leftovers). Tokens are swapped for a neutral word before Presidio reads
    the text, so the tokens themselves are not flagged. A date counts only if it contains a digit (a bare month
    name such as "April" is not identifying). Large files: only max_cells distinct cell values are checked, chosen
    at random with a fixed seed, and the result says so. Returns None if Presidio is not available."""
    an = analyzer or _analyzer()
    if an is None:
        return None
    counts = Counter()
    where = {}
    for col in san.columns:
        for v in san.df[col].dropna():
            text = str(v)
            counts[text] += 1
            where.setdefault(text, col)
    distinct = list(counts)
    checked = distinct if len(distinct) <= max_cells else random.Random(seed).sample(distinct, max_cells)
    tokens = leftovers = 0
    by_type, examples = Counter(), []
    for text in checked:
        freq = counts[text]
        tokens += len(TOKEN_RE.findall(text)) * freq
        clean = TOKEN_RE.sub("item", text)
        for r in an.analyze(text=clean, language="en", entities=PRESIDIO_ENTITIES):
            span = clean[r.start:r.end]
            if r.score < 0.5 or (r.entity_type == "DATE_TIME" and not re.search(r"\d", span)):
                continue
            leftovers += freq
            by_type[r.entity_type] += freq
            if len(examples) < 10:
                examples.append((where[text], span))
    total = tokens + leftovers
    return {"masked": tokens, "leftovers": leftovers, "coverage": (tokens / total) if total else None,
            "checked": len(checked), "distinct": len(distinct), "sampled": len(checked) < len(distinct),
            "by_type": dict(by_type), "examples": examples}


def _strings(obj, out):
    """Collect every piece of text inside a request (nested lists, dicts and SDK objects)."""
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _strings(v, out)
    elif hasattr(obj, "model_dump"):
        _strings(obj.model_dump(), out)
    elif hasattr(obj, "__dict__"):
        _strings(vars(obj), out)


def real_client_factory():
    import anthropic
    return anthropic.Anthropic()          # reads ANTHROPIC_API_KEY from the environment


class RecordingClient:
    """Wraps the AI client and keeps the text of every request's messages, so the leak check can look at what was
    really sent. Used as run_agent(..., client=RecordingClient()). Nothing is stored beyond the session."""

    def __init__(self, real=None):
        self._real = real
        self.sent = []
        self.messages = self

    def create(self, **kwargs):
        texts = []
        _strings(kwargs.get("messages"), texts)
        self.sent.append("\n".join(texts))
        if self._real is None:
            self._real = real_client_factory()
        return self._real.messages.create(**kwargs)


def leak_check(san, sent_texts):
    """Exact check: which masked original values appear in the messages sent to the AI, and how many times?
    Whole-word match, any case. A value can appear because the same word sits in a column you did not mask (for
    example the first name Jordan inside the product 'Jordan Running Shoes'), so the screen says so and lists the
    values instead of calling them proven leaks."""
    hay = "\n".join(sent_texts)
    values = {v for v in san.masker.reverse_map.values() if len(v.strip()) >= 3}
    found, instances = [], 0
    for v in sorted(values):
        n = len(re.findall(r"(?<![A-Za-z0-9_])" + re.escape(v) + r"(?![A-Za-z0-9_])", hay, re.I))
        if n:
            found.append(v)
            instances += n
    return {"checked": len(values), "found": found, "instances": instances}


def tokens_used(san, sent_texts):
    """Which of the masked values did the AI actually receive (as codes such as [NAME_0014]) in these messages?"""
    seen = set(TOKEN_RE.findall("\n".join(sent_texts)))
    return sorted(t for t in seen if t in san.masker.reverse_map)


def export_summary(san, history):
    """What the exports may say about privacy: counts, percentages and masked CODES only.
    Never the token map and never an original value (a real value that was sent is reported by its code)."""
    cov = san.coverage
    code_of = {value: code for code, value in san.masker.reverse_map.items()}
    answers = []
    for number, item in enumerate(history, start=1):
        leak = item.get("leak")
        if leak:
            answers.append({"n": number, "used": len(leak["used"]), "total": leak["total"], "messages": leak["messages"],
                            "instances": leak["instances"], "codes_sent": [code_of.get(v, "(unknown code)") for v in leak["found"]]})
    return {
        "columns": [str(c) for c in san.columns],
        "masked_items": san.total_items,
        "distinct": san.unique_values,
        "coverage_pct": round(cov["coverage"] * 100, 1) if cov and cov["coverage"] is not None else None,
        "leftovers": cov["leftovers"] if cov else None,
        "cells_checked": cov["checked"] if cov else None,
        "cells_distinct": cov["distinct"] if cov else None,
        "sampled": cov["sampled"] if cov else None,
        "answers": answers,
        "session_used": len(san.tokens_used),
        "session_messages": san.messages_sent,
        "session_instances": san.leak_instances,
        "session_codes_sent": [code_of.get(v, "(unknown code)") for v in san.leaked],
    }


def masked_runner(real_run, stats=None):
    """Wrap run_agent so the privacy layer is ON, the way the app uses it: columns whose NAMES look personal are
    masked, the question is masked with the same codes, the AI only gets the masked copy, every request is recorded
    and checked, and the answer is restored before the caller reads it. Used to run the whole test suite with
    masking on. Files with no personal-looking column are run as they are (nothing to mask)."""
    stats = stats if stats is not None else {}
    for key in ("questions", "masked_questions", "messages", "tokens_used", "real_instances_sent"):
        stats.setdefault(key, 0)
    stats.setdefault("columns", {})
    stats.setdefault("real_values_sent", set())
    cache = {}

    def run(question, df, *args, **kwargs):
        kwargs.pop("client", None)
        stats["questions"] += 1
        cols = suggest_columns(df)
        if not cols:
            return real_run(question, df, *args, **kwargs)
        key = id(df)
        if key not in cache:
            cache[key] = sanitise(df, cols)
            stats["columns"][tuple(cols)] = cache[key].total_items
        san = cache[key]
        recorder = RecordingClient()
        answer = real_run(san.mask_question(question), san.df, *args, client=recorder, **kwargs)
        result = leak_check(san, recorder.sent)
        stats["masked_questions"] += 1
        stats["messages"] += len(recorder.sent)
        stats["tokens_used"] += len(tokens_used(san, recorder.sent))
        stats["real_instances_sent"] += result["instances"]
        stats["real_values_sent"] |= set(result["found"])
        return san.restore(answer)

    run.stats = stats
    return run