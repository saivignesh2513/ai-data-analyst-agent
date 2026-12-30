"""Privacy layer: mask the columns the user picks, keep the token map in memory, put names back on request.

Pure functions (no Streamlit) so they can be tested for free. The masker is sanitize_mask.py.
The original values live only in Sanitised.masker.reverse_map, in memory. They are never written to a file,
the session record or an export.
"""
import copy
import os
import re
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

    @property
    def total_items(self):
        return sum(self.items.values())

    def mask_question(self, text):
        """Put a user's question through the SAME masker, so a typed name becomes the same token as in the data."""
        return self.masker.mask_text(text)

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
    return Sanitised(df=out, columns=columns, masker=masker, items=items, by_column=by_column,
                     unique_values=len(masker.reverse_map), lists_loaded=loaded)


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