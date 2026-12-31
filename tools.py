"""The analyst-agent tools (agent.py adds run_sql and the insight lenses; the agent has 13 in total).

Each tool has three parts, kept together in this file:
1. the function (does the calculation with pandas)
2. its entry in TOOLS (the description the model reads)
3. its entry in TOOL_FUNCTIONS (how the agent finds the function by name)

Every function takes the DataFrame as its first argument and returns either
a result (number, Series or text) or a plain-English message when it can't answer.
"""
import threading
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SERIES_CHARTS = ("clustered", "stacked", "stacked_100")


class ThreadFigures:
    """Charts made during a question. Private to each visitor's request."""

    def __init__(self):
        self._local = threading.local()

    def _items(self):
        if not hasattr(self._local, "items"):
            self._local.items = []
        return self._local.items

    def append(self, fig):
        self._items().append(fig)

    def clear(self):
        self._items().clear()

    def __len__(self):
        return len(self._items())

    def __getitem__(self, index):
        return self._items()[index]

    def __iter__(self):
        return iter(self._items())


# Charts are stored here; the app shows them after the answer.
figures = ThreadFigures()


# ---------------------------------------------------------------- functions

def get_total(df, column, date_column=None, start_date=None, end_date=None):
    if column not in df.columns:
        return f"Column '{column}' not found. Available columns: {list(df.columns)}"
    if not pd.api.types.is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric, so it cannot be summed."
    data, note = date_window(df, date_column, start_date, end_date)
    if data is None:
        return note
    total = round(float(data[column].sum()), 2)
    if note:
        return f"{total:,.2f}\n{note}"
    return total


def total_by(df, group_column, value_column, filter_column=None, filter_value=None,
             date_column=None, start_date=None, end_date=None):
    if group_column not in df.columns:
        return f"Column '{group_column}' not found. Available columns: {list(df.columns)}"
    if value_column not in df.columns:
        return f"Column '{value_column}' not found. Available columns: {list(df.columns)}"
    if not pd.api.types.is_numeric_dtype(df[value_column]):
        return f"Column '{value_column}' is not numeric."

    data = df.copy()

    if filter_column is not None and filter_value is not None:
        if filter_column not in data.columns:
            return f"Column '{filter_column}' not found. Available columns: {list(data.columns)}"
        data = data[data[filter_column].astype(str) == str(filter_value)]

    data, note = date_window(data, date_column, start_date, end_date)
    if data is None:
        return note

    if data[group_column].isnull().any():
        data[group_column] = data[group_column].astype(object).fillna("Unknown (missing)")

    result = data.groupby(group_column)[value_column].sum().sort_values(ascending=False)
    if note:
        result.attrs["note"] = note
    return result


def describe_data(df):
    lines = [f"Rows: {len(df)}"]
    lines.append(f"Columns: {df.shape[1]}")

    for col in df.columns:
        lines.append(f"- {col}: {df[col].dtype} (missing: {df[col].isnull().sum()}, distinct values: {df[col].nunique()})")

    return "\n".join(lines)


def average_of(df, column):
    if column not in df.columns:
        return f"Column '{column}' not found. Available columns: {list(df.columns)}"
    if not pd.api.types.is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric."
    return round(df[column].mean(), 2)


def list_values(df, column):
    if column not in df.columns:
        return f"Column '{column}' not found. Available columns: {list(df.columns)}"

    counts = df[column].value_counts(dropna=False)
    total_distinct = len(counts)

    lines = []
    for val, count in counts.head(20).items():
        label = "Missing (NaN)" if pd.isna(val) else str(val)
        lines.append(f"- {label}: {count}")

    if total_distinct > 20:
        lines.append(f"... showing top 20 of {total_distinct} distinct values.")

    return "\n".join(lines)


def parse_dates(series):
    parts = series.astype(str).str.extract(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}")
    first = pd.to_numeric(parts[0], errors="coerce")
    second = pd.to_numeric(parts[1], errors="coerce")
    day_first = bool((first > 12).any() and not (second > 12).any())
    return pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=day_first)


def date_window(df, date_column=None, start_date=None, end_date=None):
    """Keep only rows whose date falls from start_date to end_date (both included, as YYYY-MM-DD).
    Returns (rows, note). If something is wrong, returns (None, message for the model)."""
    if date_column is None and start_date is None and end_date is None:
        return df, None
    if date_column is None or (start_date is None and end_date is None):
        return None, "A date range needs date_column and at least one of start_date and end_date."
    if date_column not in df.columns:
        return None, f"Column '{date_column}' not found. Available columns: {list(df.columns)}"
    start = pd.to_datetime(start_date, errors="coerce") if start_date else None
    end = pd.to_datetime(end_date, errors="coerce") if end_date else None
    if (start_date and pd.isna(start)) or (end_date and pd.isna(end)):
        return None, "start_date and end_date must look like 2016-01-31 (year-month-day)."
    parsed = parse_dates(df[date_column])
    keep = parsed.notna()
    if start is not None:
        keep &= parsed >= start
    if end is not None:
        keep &= parsed < end.normalize() + pd.Timedelta(days=1)
    rows = df[keep]
    first = start_date or "the start of the file"
    last = end_date or "the end of the file"
    if len(rows) == 0:
        return None, f"No rows have {date_column} from {first} to {last}."
    note = (f"Only rows with {date_column} from {first} to {last} are included "
            f"({len(rows)} of {len(df)} rows). Dates were read as {date_convention(df[date_column])}.")
    unreadable = int(parsed.isna().sum())
    if unreadable:
        note += f" {unreadable} rows with a missing or unreadable date are left out."
    return rows, note


def revenue_by_month(df, date_column, value_column):
    if date_column not in df.columns:
        return f"Column '{date_column}' not found. Available columns: {list(df.columns)}"
    if value_column not in df.columns:
        return f"Column '{value_column}' not found. Available columns: {list(df.columns)}"
    if not pd.api.types.is_numeric_dtype(df[value_column]):
        return f"Column '{value_column}' is not numeric."

    data = df.copy()
    parsed_dates = parse_dates(data[date_column])

    # Reject columns that aren't dates (e.g., if >50% of non-null values failed to parse)
    valid_count = parsed_dates.notna().sum()
    if valid_count == 0 or valid_count < len(data) * 0.5:
        return f"Column '{date_column}' doesn't look like dates."

    # Track how many rows had invalid/missing dates and exclude them
    dropped_rows = len(data) - valid_count
    data["month"] = parsed_dates.dt.to_period("M")
    monthly = data.dropna(subset=["month"]).groupby("month")[value_column].sum()

    if dropped_rows > 0:
        return f"{monthly.to_string()}\n\nNote: {dropped_rows} rows with invalid or missing '{date_column}' values were left out."

    return monthly


def count_rows(df, filter_column=None, filter_value=None):
    if filter_column is None and filter_value is None:
        return len(df)
    if filter_column not in df.columns:
        return f"Column '{filter_column}' not found. Available columns: {list(df.columns)}"
    filtered = df[df[filter_column].astype(str) == str(filter_value)]
    if len(filtered) == 0:
        return f"No rows match {filter_column} = {filter_value}"
    return len(filtered)


def top_rows(df, sort_column, n=5, ascending=False, filter_column=None, filter_value=None):
    if sort_column not in df.columns:
        return f"Column '{sort_column}' not found. Available columns: {list(df.columns)}"
    if not pd.api.types.is_numeric_dtype(df[sort_column]):
        return f"Column '{sort_column}' is not numeric."
    data = df.copy()
    if filter_column is not None and filter_value is not None:
        if filter_column not in data.columns:
            return f"Column '{filter_column}' not found. Available columns: {list(data.columns)}"
        data = data[data[filter_column].astype(str) == str(filter_value)]
        if len(data) == 0:
            return f"No rows match {filter_column} = {filter_value}"

    n = min(n, 20)
    sorted_data = data.sort_values(by=sort_column, ascending=ascending)

    if len(sorted_data) > 0:
        cutoff_idx = min(n, len(sorted_data)) - 1
        cutoff_val = sorted_data[sort_column].iloc[cutoff_idx]

        if ascending:
            with_ties = sorted_data[sorted_data[sort_column] <= cutoff_val]
        else:
            with_ties = sorted_data[sorted_data[sort_column] >= cutoff_val]

        shown = with_ties.head(20)
    else:
        shown = sorted_data

    result = shown.to_string(index=False)

    if len(shown) > 0:
        last_val = shown[sort_column].iloc[-1]
        total_with_last_val = (sorted_data[sort_column] == last_val).sum()
        shown_with_last_val = (shown[sort_column] == last_val).sum()

        if total_with_last_val > 1:
            if total_with_last_val == shown_with_last_val:
                result += f"\n\nNote: {total_with_last_val} rows share the value {last_val} (all shown)."
            else:
                result += f"\n\nNote: {total_with_last_val} rows share the value {last_val} (only {len(shown)} total rows shown)."

    return result


def group_summary(df, group_column, agg="count", value_column=None, filter_column=None, filter_value=None,
                  date_column=None, start_date=None, end_date=None):
    valid_aggs = ["count", "sum", "mean", "nunique"]
    agg = str(agg).lower().strip()
    if agg not in valid_aggs:
        return f"Unknown aggregation '{agg}'. Valid options are: {', '.join(valid_aggs)}."

    if group_column not in df.columns:
        return f"Column '{group_column}' not found. Available columns: {list(df.columns)}"

    if agg in ["sum", "mean", "nunique"] and not value_column:
        return f"'{agg}' requires a value_column."

    if value_column is not None:
        if value_column not in df.columns:
            return f"Column '{value_column}' not found. Available columns: {list(df.columns)}"
        if agg in ["sum", "mean"] and not pd.api.types.is_numeric_dtype(df[value_column]):
            return f"Column '{value_column}' is not numeric (required for '{agg}')."

    data = df.copy()

    if filter_column is not None and filter_value is not None:
        if filter_column not in data.columns:
            return f"Column '{filter_column}' not found. Available columns: {list(data.columns)}"
        data = data[data[filter_column].astype(str) == str(filter_value)]
        if len(data) == 0:
            return f"No rows match {filter_column} = {filter_value}"

    data, note = date_window(data, date_column, start_date, end_date)
    if data is None:
        return note

    data[group_column] = data[group_column].fillna("Unknown (missing)").replace("", "Unknown (missing)")

    if agg == "count":
        grouped = data.groupby(group_column).size()
    else:
        ops = {
            "sum": lambda g: g.sum(),
            "mean": lambda g: g.mean().round(2),
            "nunique": lambda g: g.nunique(),
        }
        grouped = ops[agg](data.groupby(group_column)[value_column])

    grouped = grouped.sort_values(ascending=False)
    total_groups = len(grouped)

    if total_groups > 20:
        top_20 = grouped.head(20)
        extra = f"\n{note}" if note else ""
        return f"{top_20.to_string()}\n\nNote: Showing top 20 of {total_groups} groups.{extra}"

    if note:
        grouped.attrs["note"] = note
    return grouped


def get_ratio(
    df,
    numerator_column,
    denominator_column=None,
    group_column=None,
    filter_column=None,
    filter_value=None,
    as_percent=False,
):
    # 1. Column existence & numeric validation
    if numerator_column not in df.columns:
        return f"Column '{numerator_column}' not found. Available columns: {list(df.columns)}"
    if not pd.api.types.is_numeric_dtype(df[numerator_column]):
        return f"Column '{numerator_column}' is not numeric."

    if denominator_column is not None:
        if denominator_column not in df.columns:
            return f"Column '{denominator_column}' not found. Available columns: {list(df.columns)}"
        if not pd.api.types.is_numeric_dtype(df[denominator_column]):
            return f"Column '{denominator_column}' is not numeric."

    if group_column is not None and group_column not in df.columns:
        return f"Column '{group_column}' not found. Available columns: {list(df.columns)}"

    # 7. Work on a copy & apply text-comparison filter
    data = df.copy()
    if filter_column is not None and filter_value is not None:
        if filter_column not in data.columns:
            return f"Column '{filter_column}' not found. Available columns: {list(data.columns)}"
        data = data[data[filter_column].astype(str) == str(filter_value)]
        if len(data) == 0:
            return f"No rows match {filter_column} = {filter_value}"

    # Helper to format a single ratio safely (handles zero denominator & as_percent)
    def format_ratio(num, den):
        if den == 0:
            return "n/a (denominator is zero)"
        val = round((num / den) * (100 if as_percent else 1), 2)
        return f"{val}%" if as_percent else val

    # 3 & 4a. Ungrouped overall ratio
    if group_column is None:
        num_sum = data[numerator_column].sum()
        den_sum = len(data) if denominator_column is None else data[denominator_column].sum()
        return format_ratio(num_sum, den_sum)

    # 4b. Grouped ratio (blank group values -> "Unknown (missing)")
    data[group_column] = data[group_column].fillna("Unknown (missing)").replace("", "Unknown (missing)")

    if denominator_column is None:
        grouped = data.groupby(group_column).agg(
            _num=(numerator_column, "sum"),
            _den=(numerator_column, "size"),
        )
    else:
        grouped = data.groupby(group_column).agg(
            _num=(numerator_column, "sum"),
            _den=(denominator_column, "sum"),
        )

    # 5. Compute raw ratio for sorting (zero denominators pushed to the bottom)
    zero_mask = grouped["_den"] == 0
    raw_ratio = grouped["_num"] / grouped["_den"].where(~zero_mask, pd.NA)
    if as_percent:
        raw_ratio = raw_ratio * 100

    grouped["_sort_key"] = raw_ratio
    grouped = grouped.sort_values(by="_sort_key", ascending=False, na_position="last")

    # 6 & 7. Format output rounded to 2 decimals (with % if as_percent=True)
    formatted_lines = []
    for grp, row in grouped.iterrows():
        formatted_lines.append(f"{grp}: {format_ratio(row['_num'], row['_den'])}")

    return "\n".join(formatted_lines)


def _draw_series(ax, labels, values, as_line, number_format, horizontal=False, fill=False):
    """Draw one series on ax. Long series get a readable layout: few x labels, only the highest and lowest points labelled."""
    n = len(labels)
    x = list(range(n))
    vals = pd.Series(values, dtype=float)
    if as_line:
        ax.plot(x, vals.values, marker="o" if n <= 36 else None)
        if fill:
            ax.fill_between(x, vals.fillna(0).values, alpha=0.25)
        if n <= 24:
            marks = [i for i in x if pd.notna(vals[i])]
        else:
            marks = [int(vals.idxmax()), int(vals.idxmin())]
        for i in marks:
            ax.annotate(number_format.format(vals[i]), (i, vals[i]), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8)
        ax.margins(y=0.15)
        if fill:
            ax.set_ylim(bottom=0)
    elif horizontal:
        bars = ax.barh(x, vals.fillna(0).values)
        ax.bar_label(bars, labels=["" if pd.isna(v) else number_format.format(v) for v in vals],
                     padding=3, fontsize=8 if n <= 16 else 6)
        ax.margins(x=0.22)
        ax.set_yticks(x)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        return
    else:
        bars = ax.bar(x, vals.fillna(0).values)
        ax.bar_label(bars, labels=["" if pd.isna(v) else number_format.format(v) for v in vals],
                     padding=3, fontsize=8 if n <= 16 else 6)
        ax.margins(y=0.1)
    step = max(1, n // 12) if as_line else (1 if n <= 16 else 2)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(labels[::step], rotation=40, ha="right", fontsize=8)


def _period_chart(df, chart_type, date_column, value_column, filter_column, filter_value, agg, period, financial, pooled):
    raw = by_period(df, date_column, period, value_column, agg, financial, pooled,
                    filter_column, filter_value, _raw=True)
    if isinstance(raw, str):
        return raw
    result, full, label_of, what, basis, _partial = raw
    labels = [label_of(k) for k in full]
    n = len(labels)
    time_order = period in ("month", "quarter", "year", "week") and not pooled
    as_line = time_order and (n > 24 or chart_type in ("line", "area"))
    number_format = "{:,.0f}" if agg in ("count", "sum") else "{:,.2f}"

    fig, ax = plt.subplots(figsize=(10, 5))
    _draw_series(ax, labels, result.values, as_line, number_format, fill=(chart_type == "area" and as_line))
    title = f"{what} by {period} of {date_column} ({basis})"
    if filter_column is not None and filter_value is not None:
        title += f", {filter_column} = {filter_value}"
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(what)
    fig.tight_layout()
    figures.append(fig)
    plt.close(fig)

    lines = [f"{'Area' if (as_line and chart_type == 'area') else 'Line' if as_line else 'Bar'} chart created: {title} ({n} {'points' if as_line else 'bars'})"]
    if as_line and n > 24:
        lines.append("Only the highest and lowest points are labelled on the chart.")
    lines.append("")
    for lab, v in zip(labels, result.values):
        lines.append(f"{lab}: {'no data' if pd.isna(v) else number_format.format(v)}")
    return "\n".join(lines)


def _short_number(v, agg="sum"):
    """Short label for a bar: 79.2M, 43.8K, or 1,234 for small values."""
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.1f}B"
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 1e4:
        return f"{v / 1e3:.1f}K"
    return f"{v:,.0f}" if agg == "count" else f"{v:,.2f}"


def _series_chart(df, chart_type, group_column, series_column, value_column=None, agg="sum",
                  filter_column=None, filter_value=None, date_column=None, start_date=None, end_date=None,
                  horizontal=False):
    # 1. Validate inputs
    agg = str(agg).lower().strip()
    if agg not in ("sum", "count"):
        return f"A {chart_type} chart only supports agg='sum' or agg='count' (got '{agg}')."
    if group_column not in df.columns:
        return f"Column '{group_column}' not found. Available columns: {list(df.columns)}"
    if series_column not in df.columns:
        return f"Column '{series_column}' not found. Available columns: {list(df.columns)}"
    if group_column == series_column:
        return "group_column and series_column must be different columns."
    if agg == "sum":
        if not value_column:
            return "'sum' requires a value_column."
        if value_column not in df.columns:
            return f"Column '{value_column}' not found. Available columns: {list(df.columns)}"
        if not pd.api.types.is_numeric_dtype(df[value_column]):
            return f"Column '{value_column}' is not numeric (required for 'sum')."

    # 2. Filter, date-window, and fill blanks in both columns
    data = df.copy()
    if filter_column is not None and filter_value is not None:
        if filter_column not in data.columns:
            return f"Column '{filter_column}' not found. Available columns: {list(data.columns)}"
        data = data[data[filter_column].astype(str) == str(filter_value)]
        if len(data) == 0:
            return f"No rows match {filter_column} = {filter_value}"

    data, window_note = date_window(data, date_column, start_date, end_date)
    if data is None:
        return window_note

    data[group_column] = data[group_column].fillna("Unknown (missing)").replace("", "Unknown (missing)")
    data[series_column] = data[series_column].fillna("Unknown (missing)").replace("", "Unknown (missing)")

    # 3. Build table
    if agg == "count":
        table = data.groupby([group_column, series_column]).size().unstack(fill_value=0)
    else:
        table = data.pivot_table(index=group_column, columns=series_column,
                                 values=value_column, aggfunc="sum", fill_value=0)

    k = len(table.columns)
    if k > 6:
        return (f"series_column has {k} values; a stacked chart needs 6 or fewer. "
                "Filter to one group or pick another column.")

    if chart_type in ("stacked", "stacked_100") and (table.values < 0).any():
        return (f"The data contains negative values, and {chart_type} bars hide negatives. "
                "Use chart_type='clustered' instead.")

    # 4. Sort by total descending and keep top 10
    row_totals = table.sum(axis=1)
    table = table.loc[row_totals.sort_values(ascending=False).index]
    total_groups = len(table)
    trim_note = ""
    if total_groups > 10:
        table = table.head(10)
        trim_note = f" — showing top 10 of {total_groups} groups"

    # 5. Compute shares for 100% stacked (drop zero-total rows first)
    shares = None
    if chart_type == "stacked_100":
        non_zero = table.sum(axis=1) != 0
        table = table[non_zero]
        if len(table) == 0:
            return "All groups have a total of 0, so a 100% stacked chart cannot be drawn."
        shares = table.div(table.sum(axis=1), axis=0) * 100

    # 6. Draw the chart
    n_groups = len(table)
    x = np.arange(n_groups)
    fig, ax = plt.subplots(figsize=(10, 5))
    total_bars = n_groups * k
    number_format = "{:,.0f}" if agg == "count" else "{:,.2f}"
    draw = ax.barh if horizontal else ax.bar
    stack_key = "left" if horizontal else "bottom"

    if chart_type == "clustered":
        w = 0.8 / k
        for j, col in enumerate(table.columns):
            vals = table[col].values
            bars = draw(x - 0.4 + w * (j + 0.5), vals, w, label=str(col))
            if horizontal and total_bars <= 24:
                ax.bar_label(bars, labels=[number_format.format(v) for v in vals], padding=3, fontsize=7)
            elif not horizontal and total_bars <= 15:
                # vertical labels sit side by side, so use short forms (79.2M) to keep them from overlapping
                ax.bar_label(bars, labels=[_short_number(v, agg) for v in vals], padding=3, fontsize=7)
        if horizontal:
            ax.margins(x=0.22)
        else:
            ax.margins(y=0.12)
    else:
        base = np.zeros(n_groups, dtype=float)
        plot_table = shares if chart_type == "stacked_100" else table
        for col in plot_table.columns:
            vals = plot_table[col].values.astype(float)
            bars = draw(x, vals, label=str(col), **{stack_key: base})
            if chart_type == "stacked_100":
                labels = [f"{v:.0f}%" if v >= 5 else "" for v in vals]
                ax.bar_label(bars, labels=labels, label_type="center", fontsize=7)
            elif total_bars <= 24:
                ax.bar_label(bars, labels=[number_format.format(v) if v != 0 else "" for v in vals],
                             label_type="center", fontsize=7)
            base += vals
        if chart_type == "stacked_100":
            (ax.set_xlim if horizontal else ax.set_ylim)(0, 100)
        elif horizontal:
            ax.margins(x=0.2)
        else:
            ax.margins(y=0.12)

    metric_label = "count" if agg == "count" else value_column
    title = f"{metric_label} by {group_column} split by {series_column}"
    if filter_column is not None and filter_value is not None:
        title += f" ({filter_column} = {filter_value})"
    plot_title = title
    if window_note:
        plot_title += f"\n{start_date or 'start'} to {end_date or 'end'}"
    ax.set_title(plot_title)
    val_label = "Share of group total (%)" if chart_type == "stacked_100" else metric_label
    names = [str(idx) for idx in table.index]
    if horizontal:
        ax.set_yticks(x)
        ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_ylabel(group_column)
        ax.set_xlabel(val_label)
    else:
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
        ax.set_xlabel(group_column)
        ax.set_ylabel(val_label)
    (ax.xaxis if horizontal else ax.yaxis).set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if horizontal:
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.legend(title=series_column, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(rect=(0, 0, 0.88, 1))

    figures.append(fig)
    plt.close(fig)

    # 7. Returned text
    display_table = table.copy()
    display_table["Total"] = display_table.sum(axis=1)
    chart_name = {"clustered": "Clustered", "stacked": "Stacked", "stacked_100": "100% stacked"}[chart_type]
    header = (f"{chart_name} chart created: {metric_label} by {group_column} split by {series_column} "
              f"({n_groups} groups, {k} series){trim_note}")
    parts = [header]
    if window_note:
        parts.append(window_note)
    parts.append("")
    parts.append(display_table.to_string(float_format=lambda v: f"{v:,.2f}"))
    if chart_type == "stacked_100":
        parts.append("")
        parts.append("Share of each group's total (%):")
        parts.append(shares.round(1).to_string())

    basis_table = shares if shares is not None else table
    if shares is not None:
        fmt = lambda v: f"{v:.1f}%"
    elif agg == "count":
        fmt = lambda v: f"{v:,.0f}"
    else:
        fmt = lambda v: f"{v:,.2f}"
    scope = " (among the groups shown)" if trim_note else ""
    parts.append("")
    parts.append(f"Highest and lowest{scope}:")
    for col in basis_table.columns:
        parts.append(
            f"- {series_column} = {col}: highest {basis_table[col].idxmax()} ({fmt(basis_table[col].max())}), "
            f"lowest {basis_table[col].idxmin()} ({fmt(basis_table[col].min())})."
        )
    for grp, row in basis_table.iterrows():
        parts.append(f"- {grp}: largest piece is {row.idxmax()} ({fmt(row.max())}).")
    leaders = basis_table.idxmax(axis=1)
    for col in basis_table.columns:
        names = [str(g) for g in leaders[leaders == col].index]
        parts.append(f"- {series_column} = {col} is the largest piece in {len(names)} of {len(basis_table)} groups"
                     + (f": {', '.join(names)}." if names else "."))

    return "\n".join(parts)


def _relation_chart(df, chart_type, group_column, x_column, y_column, size_column, agg,
                    filter_column, filter_value, date_column, start_date, end_date):
    """Scatter (two measures) or bubble (three measures): one dot per group. All values come from pandas."""
    is_bubble = chart_type == "bubble"
    measures = [x_column, y_column] + ([size_column] if is_bubble else [])
    if not x_column or not y_column:
        return f"A {chart_type} chart needs x_column and y_column, the two numeric columns to compare."
    if is_bubble and not size_column:
        return "A bubble chart needs size_column, the third numeric column that sets the bubble size."
    if len(set(measures)) < len(measures):
        return "Each axis (and the bubble size) must use a different column."
    if agg not in ("sum", "mean"):
        return f"A {chart_type} chart works with agg='sum' or agg='mean'."
    for col in [group_column] + measures:
        if col not in df.columns:
            return f"Column '{col}' not found. Available columns: {list(df.columns)}"
    for col in measures:
        if not pd.api.types.is_numeric_dtype(df[col]):
            return f"'{col}' is not a number column, so it cannot be used on a {chart_type} chart."

    data = df
    if filter_column is not None and filter_value is not None:
        if filter_column not in df.columns:
            return f"Column '{filter_column}' not found. Available columns: {list(df.columns)}"
        data = data[data[filter_column].astype(str) == str(filter_value)]
    data, window_note = date_window(data, date_column, start_date, end_date)
    if data is None:
        return window_note
    data = data.copy()
    data[group_column] = data[group_column].fillna("Unknown (missing)").replace("", "Unknown (missing)")
    table = data.groupby(group_column)[measures].agg(agg)
    table = table.dropna()
    n_all = len(table)
    if n_all < 3:
        return (f"Only {n_all} group(s) to plot, which is too few for a {chart_type} chart. "
                f"Use a bar chart, or a column with more groups than '{group_column}'.")
    if n_all > 200:
        return (f"{group_column} has {n_all} groups, which is too many dots to read. "
                f"Group by a column with fewer values, or use a bar chart of the top 10.")
    if is_bubble and (table[size_column] < 0).any():
        return f"Bubble size cannot be negative, and {size_column} has negative totals."

    note = ""
    if is_bubble and n_all > 30:
        table = table.sort_values(size_column, ascending=False).head(30)
        note = (f"A bubble chart with {n_all} bubbles is unreadable, so the 30 largest by "
                f"{size_column} are shown.")
    n = len(table)

    fig, ax = plt.subplots(figsize=(9, 6))
    xs, ys = table[x_column], table[y_column]
    if is_bubble:
        top = table[size_column].max()
        sizes = 150 + 1850 * (table[size_column] / top if top > 0 else 0)
        ax.scatter(xs, ys, s=sizes, alpha=0.55, edgecolors="black", linewidths=0.6)
    else:
        ax.scatter(xs, ys, s=50, alpha=0.8, edgecolors="black", linewidths=0.5)
    if n <= 15:
        labelled = list(table.index)
    else:
        labelled = list(dict.fromkeys(list(ys.nlargest(3).index) + list(xs.nlargest(3).index)
                                       + list(ys.nsmallest(1).index)))
    for name in labelled:
        ax.annotate(str(name), (xs[name], ys[name]), textcoords="offset points", xytext=(6, 6), fontsize=8)
    verb = "total" if agg == "sum" else "average"
    per = "sum per group" if agg == "sum" else "average per group"
    ax.set_xlabel(f"{x_column} ({per})")
    ax.set_ylabel(f"{y_column} ({per})")
    title = f"{y_column} against {x_column} by {group_column}"
    if is_bubble:
        title += f"\nBubble area = {size_column} ({per})"
    ax.set_title(title, fontsize=10)
    fmt = plt.FuncFormatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.margins(0.12)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    figures.append(fig)
    plt.close(fig)

    whole = {c: bool((table[c] == table[c].round()).all()) for c in measures}

    def _num(c, v):
        return f"{v:,.0f}" if whole[c] else f"{v:,.2f}"
    shown = {c: table[c].map(lambda v, c=c: _num(c, v)) for c in measures}
    out = pd.DataFrame(shown)
    lines = [f"{'Bubble' if is_bubble else 'Scatter'} chart created: {title.replace(chr(10), ', ')} "
             f"({n} {group_column} values, one dot or bubble each, {verb} per group)"]
    if note:
        lines.append(note)
    if window_note:
        lines.append(window_note)
    hl_head = "Highest and lowest:" if n == n_all else f"Highest and lowest among these {n} only (not all {n_all}):"
    ranks = table[measures].rank(ascending=False, method="min").astype(int)
    if n > 20:
        out = out.loc[table[y_column].sort_values(ascending=False).head(15).index]
        lines += ["", f"Table: the 15 highest by {y_column} of {n} (the chart shows all {n}).", out.to_string(), "", hl_head]
    else:
        lines += ["", out.to_string(), "", hl_head]
    for c in measures:
        lines.append(f"- {c}: highest {table[c].idxmax()} ({_num(c, table[c].max())}), "
                     f"lowest {table[c].idxmin()} ({_num(c, table[c].min())}).")
    rank_frame = ranks.loc[out.index].rename(columns={c: f"{c} rank" for c in measures})
    lines += ["", f"Ranks (1 = highest of {n}{' shown' if n < n_all else ''}; ties share a rank):", rank_frame.to_string()]
    if n >= 3 and xs.nunique() > 1 and ys.nunique() > 1:
        r = float(np.corrcoef(xs.values, ys.values)[0, 1])
        lines.append(f"Correlation between {x_column} and {y_column} across these {n} points: {r:.2f} "
                     f"(1 = they rise together, -1 = one falls as the other rises, 0 = no straight-line link).")
    lines.append("A scatter or bubble chart shows whether two measures move together. It does not show that one causes the other.")
    if len(labelled) < n:
        lines.append("Labelled on the chart: " + ", ".join(str(x) for x in labelled) + ".")
    return "\n".join(lines)


def _combo_chart(df, group_column, value_column, line_column, agg, period, financial, pooled,
                 filter_column, filter_value, date_column, start_date, end_date):
    """Columns for one measure and a line (second axis) for another, by category or by period."""
    if not value_column or not line_column:
        return "A combo chart needs value_column (drawn as columns) and line_column (drawn as a line on a second axis)."
    if value_column == line_column:
        return "A combo chart needs two different columns, one for the columns and one for the line."
    if agg not in ("sum", "mean"):
        return "A combo chart works with agg='sum' or agg='mean'."
    for col in (value_column, line_column):
        if col not in df.columns:
            return f"Column '{col}' not found. Available columns: {list(df.columns)}"
        if not pd.api.types.is_numeric_dtype(df[col]):
            return f"'{col}' is not a number column, so it cannot be used on a combo chart."
    per = "sum per" if agg == "sum" else "average per"
    partial = {}
    if period is not None:
        raw_a = by_period(df, group_column, period, value_column, agg, financial, pooled,
                          filter_column, filter_value, _raw=True)
        if isinstance(raw_a, str):
            return raw_a
        raw_b = by_period(df, group_column, period, line_column, agg, financial, pooled,
                          filter_column, filter_value, _raw=True)
        if isinstance(raw_b, str):
            return raw_b
        result_a, full, label_of, _what, basis, partial = raw_a
        result_b = raw_b[0]
        labels = [label_of(k) for k in full]
        partial_labels = {label_of(k) for k in partial}
        table = pd.DataFrame({value_column: result_a.values, line_column: result_b.values}, index=labels)
        what_by = f"{period} of {group_column} ({basis})"
        window_note = None
        if len(table) > 36:
            return f"That gives {len(table)} periods, which is too many columns to read. Use a longer period such as quarter or year."
    else:
        if group_column not in df.columns:
            return f"Column '{group_column}' not found. Available columns: {list(df.columns)}"
        data = df
        if filter_column is not None and filter_value is not None:
            if filter_column not in df.columns:
                return f"Column '{filter_column}' not found. Available columns: {list(df.columns)}"
            data = data[data[filter_column].astype(str) == str(filter_value)]
        data, window_note = date_window(data, date_column, start_date, end_date)
        if data is None:
            return window_note
        data = data.copy()
        data[group_column] = data[group_column].fillna("Unknown (missing)").replace("", "Unknown (missing)")
        full_table = data.groupby(group_column)[[value_column, line_column]].agg(agg).dropna()
        full_table = full_table.sort_values(value_column, ascending=False)
        if len(full_table) < 3:
            return f"Only {len(full_table)} group(s) to plot, which is too few for a combo chart. Use a bar chart."
        table = full_table.head(10)
        partial_labels = set()
        what_by = group_column
        basis = None
        labels = [str(i) for i in table.index]
        table.index = labels
    n = len(table)
    n_all = n if period is not None else len(full_table)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    xs = list(range(n))
    bars = ax.bar(xs, table[value_column].fillna(0).values, color="#4C78A8", alpha=0.9, label=f"{value_column} (columns)")
    for i, lab in enumerate(labels):
        if lab in partial_labels:
            bars[i].set_hatch("//")
            bars[i].set_alpha(0.45)
    ax.set_ylabel(f"{value_column} (columns, {per} group)" if period is None else f"{value_column} (columns)", color="#4C78A8")
    ax2 = ax.twinx()
    ax2.plot(xs, table[line_column].values, color="#E45756", marker="o", linewidth=2, label=f"{line_column} (line)")
    ax2.set_ylabel(f"{line_column} (line)", color="#E45756")
    ax2.set_ylim(bottom=0)
    ax.set_ylim(bottom=0)
    fmt = plt.FuncFormatter(lambda v, _: f"{v:,.0f}")
    ax.yaxis.set_major_formatter(fmt)
    ax2.yaxis.set_major_formatter(fmt)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=2, fontsize=8, frameon=False)
    title = f"{value_column} (columns) and {line_column} (line) by {what_by}"
    if filter_column is not None and filter_value is not None:
        title += f", {filter_column} = {filter_value}"
    ax.set_title(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    if partial_labels:
        fig.text(0.01, 0.012, "Hatched column: the file covers only part of that period.", fontsize=7)
    figures.append(fig)
    plt.close(fig)

    whole = {c: bool((table[c].dropna() == table[c].dropna().round()).all()) for c in table.columns}

    def _num(c, v):
        return f"{v:,.0f}" if whole[c] else f"{v:,.2f}"
    shown = pd.DataFrame({c: table[c].map(lambda v, c=c: "no data" if pd.isna(v) else _num(c, v)) for c in table.columns})
    lines = [f"Combo chart created: {title} ({n} {'periods' if period is not None else group_column + ' values'}"
             + (f", {per} group" if period is None else "") + ")"]
    if period is None and n_all > n:
        lines.append(f"Showing the 10 highest {group_column} values by {value_column} of {n_all}.")
    if window_note:
        lines.append(window_note)
    lines += ["", shown.to_string(), ""]
    complete = table.drop(index=[p for p in partial_labels if p in table.index]).dropna()
    if len(complete) == 0:
        complete = table.dropna()
        partial_labels = set()
    head = "Highest and lowest" + (" among complete periods" if partial_labels else "") + ":"
    lines.append(head)
    for c in table.columns:
        lines.append(f"- {c}: highest {complete[c].idxmax()} ({_num(c, complete[c].max())}), "
                     f"lowest {complete[c].idxmin()} ({_num(c, complete[c].min())}).")
    if partial_labels:
        lines.append("Left out of the highest, lowest, ranks and correlation because the file covers too little of them: "
                     + ", ".join(f"{p} ({partial[k][0]} of {partial[k][1]} days)"
                                 for k in partial for p in [label_of(k)] if p in table.index)
                     + ". Mention them in Notes; do not name them as highest or lowest.")
    ranks = complete.rank(ascending=False, method="min").astype(int).rename(
        columns={c: f"{c} rank" for c in complete.columns})
    lines += ["", f"Ranks (1 = highest of {len(complete)}; ties share a rank):", ranks.to_string()]
    if len(complete) >= 3 and complete[value_column].nunique() > 1 and complete[line_column].nunique() > 1:
        r = float(np.corrcoef(complete[value_column].values, complete[line_column].values)[0, 1])
        lines.append(f"Correlation between {value_column} and {line_column} across these {len(complete)} points: {r:.2f} "
                     f"(1 = they rise together, -1 = one falls as the other rises, 0 = no straight-line link).")
    lines.append("The columns use the left axis and the line uses the right axis, so compare how they move, not their heights. "
                 "A combo chart does not show that one measure causes the other.")
    return "\n".join(lines)


def _waterfall_chart(df, group_column, value_column, agg, date_column, period, from_period, to_period,
                     financial, filter_column, filter_value):
    """What moved a total between two periods: start total, each group's change, end total. All numbers from pandas."""
    if not date_column or not from_period or not to_period:
        return ("A waterfall chart needs date_column, from_period and to_period, for example date_column 'Order Date', "
                "period 'year', from_period '2015' and to_period '2016'.")
    if financial:
        return "Waterfall charts use calendar periods only. Leave financial off."
    period = period or "year"
    if period not in ("year", "quarter", "month"):
        return "A waterfall chart compares two calendar years, quarters or months: period must be year, quarter or month."
    if agg not in ("sum", "count"):
        return "A waterfall chart works with agg='sum' or agg='count'."
    for col in [group_column, date_column] + ([value_column] if agg == "sum" else []):
        if col not in df.columns:
            return f"Column '{col}' not found. Available columns: {list(df.columns)}"
    if agg == "sum":
        if not value_column:
            return "A waterfall chart with agg='sum' needs value_column."
        if not pd.api.types.is_numeric_dtype(df[value_column]):
            return f"'{value_column}' is not a number column."
    data = df
    if filter_column is not None and filter_value is not None:
        if filter_column not in df.columns:
            return f"Column '{filter_column}' not found. Available columns: {list(df.columns)}"
        data = data[data[filter_column].astype(str) == str(filter_value)]
    parsed = parse_dates(data[date_column])
    if parsed.notna().sum() == 0:
        return f"Column '{date_column}' doesn't look like dates."
    data = data[parsed.notna()].copy()
    parsed = parsed[parsed.notna()]
    freq = {"year": "Y", "quarter": "Q", "month": "M"}[period]
    keys = parsed.dt.to_period(freq)
    data["_key"] = keys.astype(str)

    def norm(label):
        t = str(label).strip().upper().replace(" ", "")
        if period == "quarter" and "Q" in t and "-" in t:
            t = t.replace("-", "")
        return t
    available = sorted(data["_key"].unique())
    lookup = {norm(k): k for k in available}
    a_key, b_key = lookup.get(norm(from_period)), lookup.get(norm(to_period))
    for given, found in ((from_period, a_key), (to_period, b_key)):
        if found is None:
            return f"No rows fall in {period} '{given}'. Periods with data: {', '.join(available[:40])}."
    if a_key == b_key:
        return "from_period and to_period are the same, so there is nothing to compare."
    what = "Row count" if agg == "count" else f"Sum of {value_column}"

    def totals(key):
        rows = data[data["_key"] == key]
        return (rows.groupby(group_column).size() if agg == "count"
                else rows.groupby(group_column)[value_column].sum())
    ta, tb = totals(a_key), totals(b_key)
    table = pd.concat([ta.rename("from"), tb.rename("to")], axis=1).fillna(0)
    table["change"] = table["to"] - table["from"]
    start, end = float(table["from"].sum()), float(table["to"].sum())
    change = end - start
    if abs(table["change"].sum() - change) > 0.01:
        return "Internal check failed: the group changes do not add up to the total change. No chart was drawn."
    if len(table) < 2:
        return f"Only {len(table)} {group_column} value to compare, which is too few for a waterfall chart."

    table = table.sort_values("change", ascending=False)
    other_note = ""
    shown = table
    if len(table) > 10:
        order = table["change"].abs().sort_values(ascending=False).index
        keep = table.loc[order[:9]].sort_values("change", ascending=False)
        rest = table.drop(index=keep.index)
        shown = pd.concat([keep, pd.DataFrame({"from": [rest["from"].sum()], "to": [rest["to"].sum()],
                                               "change": [rest["change"].sum()]},
                                              index=[f"Other ({len(rest)} {group_column} values)"])])
        other_note = (f"{len(table)} {group_column} values is too many bars, so the 9 with the largest change are "
                      f"shown and the other {len(rest)} are combined as one bar.")

    # coverage of each period in the file
    first_day, last_day = parsed.min().normalize(), parsed.max().normalize()
    coverage = []
    for key in (a_key, b_key):
        p = pd.Period(key, freq=freq)
        s, e = p.start_time.normalize(), p.end_time.normalize()
        length = (e - s).days + 1
        covered = max(0, (min(e, last_day) - max(s, first_day)).days + 1)
        if covered < length:
            coverage.append((key, covered, length))

    fmtn = (lambda v: f"{v:,.0f}") if agg == "count" else (lambda v: f"{v:,.2f}")
    labels = [str(a_key)] + [str(i) for i in shown.index] + [str(b_key)]
    n = len(labels)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    c_total, c_up, c_down = "#4C78A8", "#2A9D8F", "#E4572E"
    ax.bar(0, start, color=c_total)
    running = start
    tops = [start]
    for i, ch in enumerate(shown["change"].values, start=1):
        bottom = running if ch >= 0 else running + ch
        ax.bar(i, abs(ch), bottom=bottom, color=c_up if ch >= 0 else c_down)
        ax.plot([i - 1 + 0.4, i - 0.4], [running, running], color="grey", linewidth=0.8)
        running += ch
        tops.append(max(running, running - ch))
    ax.plot([n - 2 + 0.4, n - 1 - 0.4], [running, running], color="grey", linewidth=0.8)
    ax.bar(n - 1, end, color=c_total)
    tops.append(end)
    span = max(tops) if max(tops) > 0 else 1
    ax.text(0, start + span * 0.01, fmtn(start), ha="center", va="bottom", fontsize=8)
    run = start
    for i, ch in enumerate(shown["change"].values, start=1):
        y = max(run, run + ch)
        ax.text(i, y + span * 0.01, f"{ch:+,.0f}" if agg == "count" else f"{ch:+,.2f}", ha="center", va="bottom", fontsize=7,
                color=c_up if ch >= 0 else c_down)
        run += ch
    ax.text(n - 1, end + span * 0.01, fmtn(end), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylim(bottom=min(0, running, min(tops) if tops else 0))
    ax.margins(y=0.1)
    ax.grid(axis="y", alpha=0.25)
    title = f"{what} by {group_column}: change from {a_key} to {b_key} ({period}, calendar)"
    if filter_column is not None and filter_value is not None:
        title += f", {filter_column} = {filter_value}"
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    if coverage:
        fig.text(0.01, 0.005, "The file covers only part of: " + ", ".join(f"{k} ({c} of {l} days)" for k, c, l in coverage),
                 fontsize=7)
    figures.append(fig)
    plt.close(fig)

    pct = f" ({change / start * 100:+.1f}%)" if start else ""
    lines = [f"Waterfall chart created: {title}",
             f"{what} was {fmtn(start)} in {a_key} and {fmtn(end)} in {b_key}: a change of "
             f"{('+' if change >= 0 else '-')}{fmtn(abs(change))}{pct}.",
             f"Dates were read as {date_convention(df[date_column])}."]
    if other_note:
        lines.append(other_note)
    for key, covered, length in coverage:
        lines.append(f"Warning: the file covers only {covered} of {length} days of {key}, so part of this change is "
                     f"missing data, not a real rise or fall. Say so in Notes.")
    out = pd.DataFrame({f"{a_key}": shown["from"].map(fmtn), f"{b_key}": shown["to"].map(fmtn),
                        "change": shown["change"].map(lambda v: f"{v:+,.0f}" if agg == "count" else f"{v:+,.2f}")})
    lines += ["", out.to_string(), ""]
    ups, downs = table[table["change"] > 0], table[table["change"] < 0]
    if len(ups):
        top = ups["change"].idxmax()
        lines.append(f"Largest rise: {top} ({fmtn(ups['change'].max())}). Groups that rose: {len(ups)} of {len(table)}.")
    else:
        lines.append(f"No {group_column} value rose. Groups that rose: 0 of {len(table)}.")
    if len(downs):
        bot = downs["change"].idxmin()
        lines.append(f"Largest fall: {bot} ({fmtn(abs(downs['change'].min()))}). Groups that fell: {len(downs)} of {len(table)}.")
    else:
        lines.append(f"No {group_column} value fell. Groups that fell: 0 of {len(table)}.")
    lines.append("The group changes add up exactly to the total change. A waterfall chart shows what moved the total, not why.")
    return "\n".join(lines)


def make_chart(df, chart_type, group_column, value_column=None, filter_column=None, filter_value=None,
               agg="sum", period=None, financial=False, pooled=False, order="highest",
               date_column=None, start_date=None, end_date=None, series_column=None,
               orientation=None, x_column=None, y_column=None, size_column=None, line_column=None,
               from_period=None, to_period=None):
    chart_type = chart_type.lower()
    if orientation is not None:
        orientation = str(orientation).lower().strip()
        if orientation not in ("vertical", "horizontal"):
            return "orientation must be 'vertical' or 'horizontal'."
    horizontal = orientation == "horizontal"

    if chart_type in SERIES_CHARTS:
        if not series_column:
            return f"A {chart_type} chart needs series_column, the second column to split each group by."
        return _series_chart(df, chart_type, group_column, series_column, value_column, agg,
                             filter_column, filter_value, date_column, start_date, end_date,
                             horizontal=horizontal)
    if chart_type == "waterfall":
        return _waterfall_chart(df, group_column, value_column, agg, date_column, period, from_period, to_period,
                                financial, filter_column, filter_value)
    if chart_type == "combo":
        return _combo_chart(df, group_column, value_column, line_column, agg, period, financial, pooled,
                            filter_column, filter_value, date_column, start_date, end_date)
    if chart_type in ("scatter", "bubble"):
        return _relation_chart(df, chart_type, group_column, x_column, y_column, size_column, agg,
                               filter_column, filter_value, date_column, start_date, end_date)
    if chart_type not in ["bar", "line", "area", "pie"]:
        return "Only bar, line, area, pie, clustered, stacked, stacked_100, scatter, bubble, combo and waterfall charts are supported so far."
    order = str(order).lower().strip()
    if order not in ("highest", "lowest"):
        return "order must be 'highest' or 'lowest'."

    if period is not None and chart_type == "pie":
        return "A pie chart cannot be drawn by period. Use a line, area or bar chart."

    if period is not None:
        return _period_chart(df, chart_type, group_column, value_column, filter_column, filter_value,
                             agg, period, financial, pooled)

    if chart_type in ("line", "area"):
        if not value_column:
            return "Line charts require a value_column."
        monthly = revenue_by_month(df, group_column, value_column)
        if isinstance(monthly, str):
            return monthly

        labels = list(monthly.index.astype(str))
        fig, ax = plt.subplots(figsize=(9, 5))
        _draw_series(ax, labels, monthly.values, True, "{:,.0f}", fill=(chart_type == "area"))
        title = f"{value_column} by month ({group_column})"
        ax.set_title(title)
        ax.set_xlabel("month")
        ax.set_ylabel(value_column)
        fig.tight_layout()

        figures.append(fig)
        plt.close(fig)

        note = "\nOnly the highest and lowest points are labelled on the chart." if len(labels) > 24 else ""
        return f"{'Area' if chart_type == 'area' else 'Line'} chart created: {title} ({len(monthly)} points){note}\n\n{monthly.to_string()}"

    # Bar chart powered by group_summary
    grouped = group_summary(df, group_column, agg=agg, value_column=value_column,
                            filter_column=filter_column, filter_value=filter_value,
                            date_column=date_column, start_date=start_date, end_date=end_date)
    window_note = None
    if isinstance(grouped, str):
        # If group_summary returned a "Note: Showing top 20..." string, rebuild the full list here
        if "Note: Showing top 20 of" in grouped:
            data = df.copy()
            if filter_column is not None and filter_value is not None:
                data = data[data[filter_column].astype(str) == str(filter_value)]
            data, window_note = date_window(data, date_column, start_date, end_date)
            data[group_column] = data[group_column].fillna("Unknown (missing)").replace("", "Unknown (missing)")
            if agg == "count":
                full = data.groupby(group_column).size().sort_values(ascending=False)
            elif agg == "sum":
                full = data.groupby(group_column)[value_column].sum().sort_values(ascending=False)
            elif agg == "mean":
                full = data.groupby(group_column)[value_column].mean().round(2).sort_values(ascending=False)
            else:
                full = data.groupby(group_column)[value_column].nunique().sort_values(ascending=False)
        else:
            return grouped
    else:
        full = grouped
        window_note = grouped.attrs.get("note")
    total_groups = len(full)

    pie_note = ""
    if chart_type == "pie":
        if agg not in ("count", "sum"):
            return "A pie chart only works with agg='sum' or agg='count'."
        if full.sum() == 0:
            return "All values are 0, so a pie chart cannot be drawn."
        if (full < 0).any():
            pie_note = "A pie chart cannot show negative values, so a bar chart was drawn instead."
            chart_type = "bar"
        elif total_groups > 6:
            pie_note = (f"A pie chart with {total_groups} slices is unreadable, so a bar chart of the "
                        f"{'lowest' if order == 'lowest' else 'top'} 10 was drawn instead.")
            chart_type = "bar"
    if chart_type == "pie":
        pie_label = "count" if agg == "count" else value_column
        shares = full / full.sum() * 100
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.pie(full.values, labels=[str(i) for i in full.index], startangle=90, counterclock=False,
               autopct=lambda p: f"{p:.1f}%", textprops={"fontsize": 8})
        ax.set_title(f"{pie_label} by {group_column}")
        ax.axis("equal")
        fig.tight_layout()
        figures.append(fig)
        plt.close(fig)
        pie_format = "{:,.0f}" if agg == "count" else "{:,.2f}"
        lines = [f"Pie chart created: {pie_label} by {group_column} ({total_groups} slices)", ""]
        for lab, v, s in zip(full.index, full.values, shares.values):
            lines.append(f"{lab}: {pie_format.format(v)} ({s:.1f}%)")
        lines.append(f"Total: {pie_format.format(full.sum())}")
        if window_note:
            lines.append(window_note)
        return "\n".join(lines)

    top_data = full.head(10) if order == "highest" else full.sort_values(ascending=True).head(10)
    if orientation is None and len(top_data) > 6:
        horizontal = True

    fig, ax = plt.subplots(figsize=(9, 5))
    number_format = "{:,.0f}" if agg in ("count", "nunique") else "{:,.2f}"
    _draw_series(ax, list(top_data.index.astype(str)), top_data.values, False, number_format, horizontal=horizontal)
    (ax.xaxis if horizontal else ax.yaxis).set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if horizontal:
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))

    metric_label = "count" if agg == "count" else (f"{value_column}" if agg == "sum" else f"{agg} of {value_column}")
    title = f"{metric_label} by {group_column}"
    if order == "lowest":
        title = "Lowest: " + title
    if filter_column is not None and filter_value is not None:
        title += f" ({filter_column} = {filter_value})"
    plot_title = title
    if window_note:
        plot_title += f"\n{start_date or 'start'} to {end_date or 'end'}"
    ax.set_title(plot_title)
    if horizontal:
        ax.set_ylabel(group_column)
        ax.set_xlabel(metric_label)
    else:
        ax.set_xlabel(group_column)
        ax.set_ylabel(metric_label)
    fig.tight_layout()

    figures.append(fig)
    plt.close(fig)

    summary = f"{'Horizontal bar' if horizontal else 'Bar'} chart created: {title} ({len(top_data)} bars)"
    if total_groups > 10:
        summary += f" — showing the {'lowest' if order == 'lowest' else 'top'} 10 of {total_groups} groups"
    if pie_note:
        summary = f"{pie_note}\n{summary}"

    extra = f"\n{window_note}" if window_note else ""
    share_block = ""
    if agg in ("sum", "count") and full.sum() > 0 and (full >= 0).all():
        grand = float(full.sum())
        fmt_v = (lambda v: f"{v:,.0f}") if agg == "count" else (lambda v: f"{v:,.2f}")
        rows = [f"Share of the total ({fmt_v(grand)} across {total_groups} groups):"]
        rows += [f"- {lab}: {v / grand * 100:.2f}%" for lab, v in top_data.items()]
        rows.append(f"The {len(top_data)} shown together: {fmt_v(float(top_data.sum()))} "
                    f"({float(top_data.sum()) / grand * 100:.2f}% of the total).")
        if total_groups > len(top_data):
            small = full.idxmin()
            rows.append(f"Smallest of all {total_groups}: {small} ({fmt_v(float(full.min()))}, "
                        f"{float(full.min()) / grand * 100:.2f}%).")
        share_block = "\n\n" + "\n".join(rows)
    return f"{summary}{extra}\n\n{top_data.to_string(float_format=number_format.format)}{share_block}"


MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PERIODS = ("month", "quarter", "year", "week", "weekday", "hour")
AGGS = ("sum", "mean", "count", "min", "max")


def date_convention(series):
    """Say in words how the dates in this column were read."""
    parts = series.astype(str).str.extract(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}")
    first = pd.to_numeric(parts[0], errors="coerce")
    second = pd.to_numeric(parts[1], errors="coerce")
    if first.isna().all():
        return "year first (for example 2026-03-15), so there is no day/month ambiguity"
    a, b = bool((first > 12).any()), bool((second > 12).any())
    if a and not b:
        return "day/month/year (some first numbers are above 12)"
    if b and not a:
        return "month/day/year (some second numbers are above 12)"
    if a and b:
        return "a mix of day/month/year and month/day/year; each date was read by whichever order is possible"
    return "month/day/year, assumed because every date could be read either way"


def _partial_periods(parsed, full, period, financial, threshold=0.75):
    """First or last periods that the file covers by less than 75% of their days: {period key: (days covered, days in period)}."""
    if len(full) < 2:
        return {}
    first_day, last_day = parsed.min().normalize(), parsed.max().normalize()
    found = {}
    for k in (full[0], full[-1]):
        if isinstance(k, pd.Period):
            start, end = k.start_time.normalize(), k.end_time.normalize()
        elif financial:
            start, end = pd.Timestamp(k - 1, 7, 1), pd.Timestamp(k, 6, 30)
        else:
            start, end = pd.Timestamp(k, 1, 1), pd.Timestamp(k, 12, 31)
        length = (end - start).days + 1
        covered = (min(end, last_day) - max(start, first_day)).days + 1
        if covered / length < threshold:
            found[k] = (covered, length)
    return found


def by_period(df, date_column, period="month", value_column=None, agg="sum",
              financial=False, pooled=False, filter_column=None, filter_value=None, _raw=False):
    if date_column not in df.columns:
        return f"Column '{date_column}' not found. Available columns: {list(df.columns)}"
    if period not in PERIODS:
        return f"Period must be one of {list(PERIODS)}."
    if agg not in AGGS:
        return f"Aggregation must be one of {list(AGGS)}."
    if agg != "count":
        if value_column is None:
            return f"Aggregation '{agg}' needs a value_column."
        if value_column not in df.columns:
            return f"Column '{value_column}' not found. Available columns: {list(df.columns)}"
        if not pd.api.types.is_numeric_dtype(df[value_column]):
            return f"Column '{value_column}' is not numeric."
    if pooled and period in ("year", "week"):
        return "Pooling across years only makes sense for month or quarter."

    data = df.copy()
    if filter_column is not None and filter_value is not None:
        if filter_column not in data.columns:
            return f"Column '{filter_column}' not found. Available columns: {list(data.columns)}"
        data = data[data[filter_column].astype(str) == str(filter_value)]
        if len(data) == 0:
            return f"No rows match {filter_column} = {filter_value}"

    if period == "hour":
        convention = "24-hour clock times"
        parsed = pd.to_datetime(data[date_column], errors="coerce", format="mixed")
        if parsed.notna().any() and parsed.dt.hour[parsed.notna()].nunique() == 1 \
                and not data[date_column].astype(str).str.contains(":").any():
            return f"Column '{date_column}' holds dates without a time of day, so I can't group it by hour."
    else:
        convention = date_convention(data[date_column])
        parsed = parse_dates(data[date_column])
    unreadable = int(parsed.isna().sum())
    data = data[parsed.notna()]
    parsed = parsed[parsed.notna()]
    if len(data) == 0:
        return f"Column '{date_column}' doesn't look like dates or times, so I can't group it by {period}."

    # one key per row, plus the full ordered list of labels
    if period == "weekday":
        key = parsed.dt.dayofweek
        full = list(range(7))
        label_of = lambda d: DAY_NAMES[d]
    elif period == "hour":
        key = parsed.dt.hour
        full = list(range(int(key.min()), int(key.max()) + 1))
        label_of = lambda h: f"{h:02d}:00 to {h:02d}:59"
    elif pooled:
        if period == "month":
            start = 7 if financial else 1
            order = [((start - 1 + i) % 12) + 1 for i in range(12)]
            key = parsed.dt.month
            labels = {m: MONTH_NAMES[m - 1] for m in order}
        else:
            if financial:
                key = ((parsed.dt.month - 7) % 12) // 3 + 1
                labels = {1: "FQ1 (Jul to Sep)", 2: "FQ2 (Oct to Dec)", 3: "FQ3 (Jan to Mar)", 4: "FQ4 (Apr to Jun)"}
            else:
                key = parsed.dt.quarter
                labels = {q: f"Q{q}" for q in (1, 2, 3, 4)}
            order = [1, 2, 3, 4]
        full = order
        label_of = labels.get
    else:
        if period == "month":
            per = parsed.dt.to_period("M")
            full = list(pd.period_range(per.min(), per.max(), freq="M"))
            label_of = lambda p: str(p)
        elif period == "quarter":
            per = parsed.dt.to_period("Q-JUN" if financial else "Q")
            full = list(pd.period_range(per.min(), per.max(), freq=per.dtype.freq))
            if financial:
                label_of = lambda p: (f"FY{p.qyear} Q{p.quarter} "
                                      f"({MONTH_NAMES[p.start_time.month - 1]} to {MONTH_NAMES[p.end_time.month - 1]} {p.end_time.year})")
            else:
                label_of = lambda p: f"{p.year} Q{p.quarter}"
        elif period == "year":
            if financial:
                per = parsed.dt.to_period("Q-JUN").dt.qyear
                label_of = lambda y: f"FY{y} (Jul {y - 1} to Jun {y})"
            else:
                per = parsed.dt.year
                label_of = lambda y: str(y)
            full = list(range(int(per.min()), int(per.max()) + 1))
        else:
            per = parsed.dt.to_period("W")
            full = list(pd.period_range(per.min(), per.max(), freq="W"))
            label_of = lambda p: f"week of {p.start_time.date()}"
        key = per

    if len(full) > 400:
        return f"That would give {len(full)} periods, which is too many to list. Try a longer period."

    if agg == "count":
        grouped = data.groupby(key.values).size()
    else:
        grouped = data[value_column].groupby(key.values).agg(agg)
    grouped = grouped.dropna()
    result = grouped.reindex(full)
    empty = int(result.isna().sum())
    if agg in ("sum", "count"):
        result = result.fillna(0)

    is_count = agg == "count"
    fmt = (lambda v: f"{int(v):,}") if is_count else (lambda v: f"{v:,.2f}")
    if period == "weekday":
        basis = "all weeks combined, Monday first"
    elif period == "hour":
        basis = "all days combined"
    else:
        basis = ("financial, July to June" if financial else "calendar") + (", pooled across years" if pooled else ", in time order")
    what = "Row count" if is_count else f"{agg.capitalize()} of {value_column}"
    if _raw:  # used by make_chart: the numbers and labels, before they are turned into text
        partial_raw = _partial_periods(parsed, full, period, financial) if not pooled and period not in ("weekday", "hour") else {}
        return result, full, label_of, what, basis, partial_raw
    lines = [f"{what} by {period} of {date_column} ({basis}).",
             f"{'Times' if period == 'hour' else 'Dates'} were read as {convention}."]
    if unreadable:
        lines.append(f"{unreadable} rows with a missing or unreadable date are left out.")
    partial = _partial_periods(parsed, full, period, financial) if not pooled and period not in ("weekday", "hour") else {}
    for k in full:
        v = result.loc[k] if not isinstance(full[0], pd.Period) else result.loc[k]
        note = f" (partial: the file covers {partial[k][0]} of {partial[k][1]} days of this period)" if k in partial else ""
        lines.append(f"{label_of(k)}: {'no data' if pd.isna(v) else fmt(v)}{note}")
    complete = grouped.drop(index=[k for k in partial if k in grouped.index]) if partial else grouped
    if partial and len(complete) == 0:
        complete = grouped
        partial = {}
    hi, lo = complete.max(), complete.min()
    hi_labels = ", ".join(label_of(k) for k in complete[complete == hi].index)
    lo_labels = ", ".join(label_of(k) for k in complete[complete == lo].index)
    if partial:
        lines.append(f"Highest among complete periods: {hi_labels} ({fmt(hi)}). Lowest among complete periods: {lo_labels} ({fmt(lo)}).")
        left_out = ", ".join(f"{label_of(k)} ({fmt(grouped[k])})" for k in partial if k in grouped.index)
        if left_out:
            lines.append(f"Left out of the highest and lowest because the file covers too little of them: {left_out}. Mention them in Notes; do not name them as highest or lowest.")
    else:
        lines.append(f"Highest: {hi_labels} ({fmt(hi)}). Lowest among periods with rows: {lo_labels} ({fmt(lo)}).")
    if empty:
        lines.append(f"{empty} periods in the range have no rows" + (" and are shown as 0." if agg in ("sum", "count") else "."))
    return "\n".join(lines)


# ------------------------------------------------- descriptions for the model

TOOLS = [
    {"name": "get_total",
     "description": "Returns the sum of one numeric column across all rows, or only across rows in a date range when date_column and start_date or end_date are given. Use for overall totals and for a single total over a period such as a quarter, a month or a date range.",
     "input_schema": {"type": "object",
         "properties": {
             "column": {"type": "string", "description": "Column to sum, e.g. revenue"},
             "date_column": {"type": "string", "description": "Optional. The date column, used with start_date and end_date."},
             "start_date": {"type": "string", "description": "Optional. First date to include, as YYYY-MM-DD."},
             "end_date": {"type": "string", "description": "Optional. Last date to include, as YYYY-MM-DD."}},
         "required": ["column"]}},

    {"name": "total_by",
     "description": "Returns the sum of a numeric column for each group in another column, sorted highest to lowest. Optionally restrict to rows where one column equals a value (for example, only the West region). Rows with a blank group value appear as a group labelled 'Unknown (missing)', meaning the value was blank in the original file. Use for questions like 'revenue by region' or 'top products in the West'.",
     "input_schema": {"type": "object",
         "properties": {
             "group_column": {"type": "string", "description": "Column to group by, e.g. region"},
             "value_column": {"type": "string", "description": "Numeric column to sum, e.g. revenue"},
             "filter_column": {"type": "string", "description": "Optional. Column to filter on, e.g. region"},
             "filter_value": {"type": "string", "description": "Optional. Value filter_column must equal, e.g. West"},
             "date_column": {"type": "string", "description": "Optional. The date column, used with start_date and end_date."},
             "start_date": {"type": "string", "description": "Optional. First date to include, as YYYY-MM-DD."},
             "end_date": {"type": "string", "description": "Optional. Last date to include, as YYYY-MM-DD."}},
         "required": ["group_column", "value_column"]}},

    {"name": "describe_data",
     "description": "Describes the uploaded file: number of rows and columns, each column's name and type, and missing values per column. Use this for questions about the file's structure or to check which columns exist.",
     "input_schema": {"type": "object", "properties": {}}},

    {"name": "average_of",
     "description": "Returns the average (mean) of one numeric column across all rows. Use for questions like 'what is the average order value' or 'what is the average quantity per order'.",
     "input_schema": {"type": "object",
         "properties": {"column": {"type": "string", "description": "The name of the numeric column to average."}},
         "required": ["column"]}},

    {"name": "list_values",
     "description": "Returns the distinct values in a column and how often each appears (including missing values, up to the top 20). Use this to check what values a column holds before filtering on it.",
     "input_schema": {"type": "object",
         "properties": {"column": {"type": "string", "description": "The name of the column to inspect."}},
         "required": ["column"]}},

    {"name": "count_rows",
     "description": "Counts rows. With no inputs it returns the total number of rows. With filter_column and filter_value it counts only rows where that column equals that value. Use for one specific count, such as 'how many orders came from the West'.",
     "input_schema": {"type": "object",
         "properties": {
             "filter_column": {"type": "string", "description": "Optional. Column to filter on, e.g. region"},
             "filter_value": {"type": "string", "description": "Optional. Value the column must equal, e.g. West"}}}},

    {"name": "top_rows",
     "description": "Returns individual rows (single orders) with the highest or lowest values in a numeric column, maximum 20 rows, and notes when rows tie. Use for questions like 'which order had the highest revenue' or 'what is the lowest quantity'. For totals per group, use total_by instead.",
     "input_schema": {"type": "object",
         "properties": {
             "sort_column": {"type": "string", "description": "Numeric column to rank by, e.g. revenue"},
             "n": {"type": "integer", "description": "Optional. How many rows to return (default 5, maximum 20)."},
             "ascending": {"type": "boolean", "description": "Optional. False (default) for highest values first, True for lowest first."},
             "filter_column": {"type": "string", "description": "Optional. Column to filter on before ranking, e.g. region."},
             "filter_value": {"type": "string", "description": "Optional. Value filter_column must equal, e.g. West."}},
         "required": ["sort_column"]}},

    {"name": "group_summary",
     "description": "Groups the table by a column and computes 'count' (rows per group), 'sum', 'mean' (averages per group), or 'nunique' (distinct values of value_column per group). Use for row counts per category, averages per group, or distinct counts (such as unique orders or customers).",
     "input_schema": {"type": "object",
         "properties": {
             "group_column": {"type": "string", "description": "The column to group by."},
             "agg": {"type": "string", "enum": ["count", "sum", "mean", "nunique"],
                     "description": "Aggregation type: 'count' for rows per group, 'sum' for totals, 'mean' for averages, 'nunique' for distinct count of value_column."},
             "value_column": {"type": "string", "description": "Column to aggregate. Required for 'sum', 'mean', and 'nunique'; omit or leave null for 'count'."},
             "filter_column": {"type": "string", "description": "Optional column name to filter on before grouping."},
             "filter_value": {"type": "string", "description": "Optional value that filter_column must equal."},
             "date_column": {"type": "string", "description": "Optional. The date column, used with start_date and end_date."},
             "start_date": {"type": "string", "description": "Optional. First date to include, as YYYY-MM-DD."},
             "end_date": {"type": "string", "description": "Optional. Last date to include, as YYYY-MM-DD."}},
         "required": ["group_column", "agg"]}},

    {"name": "get_ratio",
     "description": ("Computes a ratio or rate by dividing the sum of numerator_column by the sum of denominator_column "
                     "(or by row count if denominator_column is omitted). Use for profit margins, conversion rates, "
                     "revenue per unit, or average value per transaction—overall or grouped by category."),
     "input_schema": {"type": "object",
         "properties": {
             "numerator_column": {"type": "string", "description": "Numeric column for the numerator (summed)."},
             "denominator_column": {"type": "string", "description": "Optional numeric column for the denominator (summed). Omit or leave null to divide by row count."},
             "group_column": {"type": "string", "description": "Optional column to group ratios by (sorted highest to lowest)."},
             "filter_column": {"type": "string", "description": "Optional column name to filter on before computing the ratio."},
             "filter_value": {"type": "string", "description": "Optional value that filter_column must equal."},
             "as_percent": {"type": "boolean", "description": "Set to true when the user asks for a percentage, rate, or margin (multiplies by 100 and adds '%')."}},
         "required": ["numerator_column"]}},

    {"name": "make_chart",
     "description": "Creates a chart. 'bar' compares categories (10 highest groups by default, or the 10 lowest with order='lowest'; agg 'count', 'sum', 'mean' or 'nunique'). 'line' shows a monthly trend over time (group_column is a date column, value_column numeric). 'area' is a line with the area under it filled, for the size of a total over time (same inputs as 'line', including period). 'pie' shows one measure's parts of a whole for 6 or fewer groups (agg 'sum' or 'count'); with more groups it draws a bar chart instead and says why. To chart by month, quarter, year, week, weekday or hour of the day, set period (group_column is then the date or time column; agg may also be 'min' or 'max'); use the same financial and pooled settings as the by_period tool. 'clustered' puts each group's pieces side by side, 'stacked' stacks them to show how each total is made up, 'stacked_100' shows each group's mix as shares of 100%. These three need series_column, and agg must be 'sum' or 'count'. 'scatter' compares two numeric measures with one dot per group (group_column is what each dot is, such as Country or Item Type; x_column and y_column are the two measures, each added up per group with agg 'sum' or 'mean'); 'bubble' adds a third measure, size_column, as the bubble area. They show whether measures move together, never over time. 'combo' draws one measure as columns (value_column) and another as a line on a second axis (line_column), either by category (group_column) or over time (set period, with group_column as the date column); agg 'sum' or 'mean' applies to both. 'waterfall' shows what moved a total between two calendar periods: group_column is the column to break the change down by (for example Region), value_column the measure (agg 'sum' or 'count'), date_column the date column, period 'year', 'quarter' or 'month', and from_period and to_period the two periods, such as '2015' and '2016' (quarters like '2016Q1', months like '2016-03'). It draws the start total, each group's change and the end total. Use whenever the user asks for a chart or asks how a metric changed over time.",
     "input_schema": {"type": "object",
         "properties": {
             "chart_type": {"type": "string", "enum": ["bar", "line", "area", "pie", "clustered", "stacked", "stacked_100", "scatter", "bubble", "combo", "waterfall"]},
             "group_column": {"type": "string", "description": "Column to group by, or the date column for a line chart."},
             "value_column": {"type": "string", "description": "Numeric column to total, e.g. revenue. Not needed for bar charts with agg='count'."},
             "filter_column": {"type": "string", "description": "Optional. Column to filter on."},
             "filter_value": {"type": "string", "description": "Optional. Value filter_column must equal."},
             "agg": {"type": "string", "enum": ["count", "sum", "mean", "nunique", "min", "max"],
                     "description": "Aggregation for bar charts (default 'sum'). Use 'count' for row counts per category without needing value_column. 'min' and 'max' work only with period."},
             "period": {"type": "string", "enum": ["month", "quarter", "year", "week", "weekday", "hour"],
                        "description": "Optional. Group a date or time column by this period instead of by category."},
             "financial": {"type": "boolean", "description": "With period: true for Australian financial quarters and years (July to June)."},
             "pooled": {"type": "boolean", "description": "With period month or quarter: true to combine the same month or quarter across years."},
             "order": {"type": "string", "enum": ["highest", "lowest"],
                       "description": "For bar charts by category: 'highest' (default) shows the 10 largest groups, 'lowest' the 10 smallest. Use 'lowest' for questions about the lowest, least or worst group."},
             "date_column": {"type": "string", "description": "Optional. The date column, used with start_date and end_date."},
             "start_date": {"type": "string", "description": "Optional. First date to include, as YYYY-MM-DD."},
             "end_date": {"type": "string", "description": "Optional. Last date to include, as YYYY-MM-DD."},
             "series_column": {"type": "string", "description": "Only for clustered, stacked and stacked_100 charts: the second column that splits each group, with 6 or fewer values, e.g. Sales Channel."},
             "x_column": {"type": "string", "description": "Only for scatter and bubble charts: the numeric column for the horizontal axis."},
             "y_column": {"type": "string", "description": "Only for scatter and bubble charts: the numeric column for the vertical axis."},
             "from_period": {"type": "string", "description": "Only for waterfall charts: the earlier period to compare from, e.g. 2015, 2016Q1 or 2016-03."},
             "to_period": {"type": "string", "description": "Only for waterfall charts: the later period to compare to, in the same style as from_period."},
             "size_column": {"type": "string", "description": "Only for bubble charts: the numeric column that sets the bubble area (not negative)."},
             "line_column": {"type": "string", "description": "Only for combo charts: the numeric column drawn as the line on the second axis. value_column is drawn as the columns."},
             "orientation": {"type": "string", "enum": ["vertical", "horizontal"],
                             "description": "For bar, clustered, stacked and stacked_100 charts: 'horizontal' puts the categories on the vertical axis, 'vertical' keeps them along the bottom. Leave unset for plain bar charts, which switch to horizontal automatically when there are more than 6 bars. Not used for charts over time."}},
         "required": ["chart_type", "group_column"]}},

    {"name": "by_period",
     "description": "Groups rows by month, quarter, year, week, weekday (Monday to Sunday) or hour of the day, using a date column (or a time column for hour), and returns a total, average, count, minimum or maximum for each period, in time order, with empty periods shown, plus the highest and lowest periods and how the dates were read. Use for any question about months, quarters, years, weeks, weekdays or hours, such as 'revenue by quarter', 'orders per month', 'which weekday is busiest' or 'what is the busiest hour'. Set financial to true for Australian financial years (July to June). Set pooled to true to add up the same month or quarter across all years (for example all Februaries together) instead of listing each period in time order.",
     "input_schema": {"type": "object",
         "properties": {
             "date_column": {"type": "string", "description": "The date column, e.g. order_date. For period hour, use the column holding the time of day, e.g. appointment_time."},
             "period": {"type": "string", "enum": ["month", "quarter", "year", "week", "weekday", "hour"], "description": "How to group. weekday and hour combine all weeks or all days."},
             "value_column": {"type": "string", "description": "Numeric column to add up or average. Leave out when counting rows."},
             "agg": {"type": "string", "enum": ["sum", "mean", "count", "min", "max"], "description": "What to calculate per period. Default sum. Use count for the number of rows."},
             "financial": {"type": "boolean", "description": "True for financial quarters and years starting in July. Default false (calendar)."},
             "pooled": {"type": "boolean", "description": "True to combine the same month or quarter across years. Default false (time order)."},
             "filter_column": {"type": "string", "description": "Optional. Column to filter on, e.g. region"},
             "filter_value": {"type": "string", "description": "Optional. Value filter_column must equal, e.g. West"}},
         "required": ["date_column", "period"]}},
]

# Lookup the agent uses to run whichever tool the model asks for.
TOOL_FUNCTIONS = {
    "get_total": get_total,
    "total_by": total_by,
    "describe_data": describe_data,
    "average_of": average_of,
    "list_values": list_values,
    "count_rows": count_rows,
    "top_rows": top_rows,
    "group_summary": group_summary,
    "get_ratio": get_ratio,
    "make_chart": make_chart,
    "by_period": by_period,
}

# Fails loudly at import time if a tool is described but has no function, or the reverse.
_described = {t["name"] for t in TOOLS}
_available = set(TOOL_FUNCTIONS)
if _described != _available:
    raise RuntimeError(f"tools.py is out of sync. Only in TOOLS: {_described - _available}. "
                       f"Only in TOOL_FUNCTIONS: {_available - _described}.")