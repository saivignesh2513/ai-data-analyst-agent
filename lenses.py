"""insight_lenses: fixed, deterministic checks that help explain WHY a number is what it is.

The agent says which column plays which role; every lens is computed with pandas, only when its columns are given,
and each lens says what it used. The model's job afterwards is to explain the results, label any reason
that is a guess as a guess, and never invent figures.
"""
import pandas as pd

from tools import parse_dates, date_convention

LONG_WINDOW_DAYS = 365


def _n(x, d=2):
    return f"{x:,.{d}f}"


def _pct(x):
    return f"{x * 100:.1f}%"


def _numeric(df, col, label):
    if col not in df.columns:
        return f"Column '{col}' ({label}) not found. Available columns: {list(df.columns)}"
    if not pd.api.types.is_numeric_dtype(df[col]):
        return f"Column '{col}' ({label}) is not numeric."
    return None


def insight_lenses(df, value_column=None, group_column=None, date_column=None,
                   units_column=None, cost_column=None, end_date_column=None):
    """value_column: the measure to explain (leave empty to count rows). group_column: what to break it down by.
    date_column: when each row happened. units_column: quantity sold. cost_column: cost of the same rows.
    end_date_column: a second date, such as the ship date, for the speed lens."""
    for col, label in ((value_column, "value"), (units_column, "units"), (cost_column, "cost")):
        if col:
            problem = _numeric(df, col, label)
            if problem:
                return problem
    for col, label in ((group_column, "group"), (date_column, "date"), (end_date_column, "end date")):
        if col and col not in df.columns:
            return f"Column '{col}' ({label}) not found. Available columns: {list(df.columns)}"

    data = df.copy()
    data["_v"] = data[value_column] if value_column else 1.0
    measure = value_column or "row count"
    out, skipped = [], []
    total = data["_v"].sum()
    out.append(f"Lens 0, overall: {measure} total {_n(total)} across {len(data):,} rows (average {_n(total / len(data))} per row).")

    # dates
    when = None
    if date_column:
        when = parse_dates(data[date_column])
        data["_when"] = when
        bad = int(when.isna().sum())
        out.append(f"Dates in '{date_column}' were read as {date_convention(data[date_column])}"
                   + (f"; {bad:,} rows with no usable date are left out of the date lenses." if bad else "."))
    else:
        skipped.append("trend, drivers and seasonality (no date_column given)")

    # concentration
    if group_column:
        g = data.groupby(group_column, dropna=False)["_v"].sum().sort_values(ascending=False)
        share = g / g.sum() if g.sum() else g
        cum = share.cumsum()
        to80 = int((cum < 0.8).sum() + 1)
        top3 = ", ".join(f"{k} {_pct(v)}" for k, v in share.head(3).items())
        out.append(f"Lens 1, concentration by '{group_column}': {len(g):,} groups. The largest three are {top3}. "
                   f"{to80} group(s) make up 80% of the {measure}.")
    else:
        skipped.append("concentration, margin by group and speed by group (no group_column given)")

    # margin
    if cost_column and value_column and "profit" in value_column.lower():
        skipped.append("margin (value_column is a profit column; margin needs a revenue column as value_column)")
    elif cost_column and value_column:
        cost = data[cost_column].sum()
        margin = (total - cost) / total if total else float("nan")
        line = f"Lens 2, margin: {measure} {_n(total)} less {cost_column} {_n(cost)} leaves {_n(total - cost)}, a margin of {_pct(margin)}."
        if group_column:
            gm = data.groupby(group_column, dropna=False).agg(v=("_v", "sum"), c=(cost_column, "sum"))
            gm = gm[gm["v"] != 0]
            gm["m"] = (gm["v"] - gm["c"]) / gm["v"]
            gm = gm.sort_values("m", ascending=False)
            line += (f" By '{group_column}' the highest margin is {gm.index[0]} at {_pct(gm['m'].iloc[0])} "
                     f"and the lowest is {gm.index[-1]} at {_pct(gm['m'].iloc[-1])}.")
        out.append(line)
    elif cost_column:
        skipped.append("margin (it needs value_column and cost_column)")
    else:
        skipped.append("margin (no cost_column given)")

    # speed
    if end_date_column and date_column:
        days = (parse_dates(data[end_date_column]) - when).dt.days
        days = days[days.notna()]
        if len(days):
            line = f"Lens 3, speed: on average {_n(days.mean(), 1)} days from '{date_column}' to '{end_date_column}' (median {_n(days.median(), 1)}, longest {int(days.max())})."
            if group_column:
                gd = days.groupby(data[group_column]).mean().sort_values()
                line += f" By '{group_column}' the fastest is {gd.index[0]} ({_n(gd.iloc[0], 1)} days) and the slowest is {gd.index[-1]} ({_n(gd.iloc[-1], 1)} days)."
            out.append(line)
    else:
        skipped.append("speed (it needs date_column and end_date_column)")

    # trend, drivers, price and volume
    if when is not None and when.notna().any():
        last = when.max()
        recent_start = last - pd.Timedelta(days=LONG_WINDOW_DAYS)
        prior_start = last - pd.Timedelta(days=2 * LONG_WINDOW_DAYS)
        recent = data[(when > recent_start) & (when <= last)]
        prior = data[(when > prior_start) & (when <= recent_start)]
        if len(prior) == 0:
            skipped.append("trend and drivers (the file covers less than two years of dates)")
        else:
            r, p = recent["_v"].sum(), prior["_v"].sum()
            change = r - p
            out.append(
                f"Lens 4, trend: the last 365 days ({recent_start.date() + pd.Timedelta(days=1)} to {last.date()}) total {_n(r)}, "
                f"against {_n(p)} in the 365 days before that ({(prior_start + pd.Timedelta(days=1)).date()} to {recent_start.date()}): "
                f"a change of {_n(change)} ({_pct(change / p) if p else 'n/a'}).")
            if group_column:
                dr = (recent.groupby(group_column, dropna=False)["_v"].sum()
                      .sub(prior.groupby(group_column, dropna=False)["_v"].sum(), fill_value=0).sort_values())
                down = ", ".join(f"{k} {_n(v)}" for k, v in dr.head(3).items() if v < 0) or "none"
                up = ", ".join(f"{k} +{_n(v)}" for k, v in dr.tail(3)[::-1].items() if v > 0) or "none"
                out.append(f"Lens 5, drivers by '{group_column}' (change between the same two windows): biggest falls {down}; biggest rises {up}.")
            if units_column and value_column:
                ru, pu = recent[units_column].sum(), prior[units_column].sum()
                if ru and pu:
                    rp, pp = r / ru, p / pu
                    volume_effect = (ru - pu) * pp
                    price_effect = (rp - pp) * ru
                    out.append(
                        f"Lens 6, price and volume: units went from {_n(pu, 0)} to {_n(ru, 0)} ({_pct(ru / pu - 1)}), "
                        f"and {measure} per unit from {_n(pp)} to {_n(rp)} ({_pct(rp / pp - 1)}). "
                        f"Of the {_n(change)} change, {_n(volume_effect)} comes from the change in units and {_n(price_effect)} from the change in {measure} per unit.")
        # seasonality
        monthly = data.dropna(subset=["_when"]).copy()
        first, lastd = when.min(), when.max()
        monthly["_ym"] = monthly["_when"].dt.to_period("M")
        mt = monthly.groupby("_ym")["_v"].sum()
        # leave out a first or last month that is only partly in the file
        if first.day > 1:
            mt = mt.drop(first.to_period("M"), errors="ignore")
        if lastd != lastd.to_period("M").end_time.normalize() and lastd.day < lastd.days_in_month:
            mt = mt.drop(lastd.to_period("M"), errors="ignore")
        years = mt.index.year.nunique()
        if years >= 2 and len(mt) >= 18:
            by_cal = mt.groupby(mt.index.month).mean()
            idx = by_cal / by_cal.mean()
            names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            hi, lo = idx.idxmax(), idx.idxmin()
            out.append(
                f"Lens 7, seasonality: across {years} years of complete months, {names[hi - 1]} is the strongest month "
                f"({idx[hi]:.2f} times the average month) and {names[lo - 1]} the weakest ({idx[lo]:.2f} times). "
                f"Average month {_n(by_cal.mean())}.")
        else:
            skipped.append("seasonality (it needs at least two years and 18 complete months)")
    if skipped:
        out.append("Not computed: " + "; ".join(skipped) + ".")
    out.append("These are calculated facts, not causes. Any reason you give for them is a guess unless the data shows it, and must be labelled as one.")
    return "\n".join(out)


LENSES_TOOL = {
    "name": "insight_lenses",
    "description": (
        "Runs fixed checks that help explain WHY a number is what it is: concentration (how much a few groups make up), "
        "margin, speed between two dates, the trend of the last 365 days against the 365 days before, which groups "
        "drove that change, price against volume, and seasonality. Use it for 'why' or 'what is driving' questions, "
        "after the basic figure has been given by another tool. Say which column plays which role. "
        "Leave out any role the file does not have; the lenses that need it are skipped and listed as not computed. "
        "value_column is the measure to explain (leave empty to count rows). The output is facts only: "
        "label any reason you offer as a possible reason, with how sure you are."),
    "input_schema": {"type": "object", "properties": {
        "value_column": {"type": "string", "description": "Numeric measure to explain, for example revenue. Omit to count rows."},
        "group_column": {"type": "string", "description": "What to break it down by, for example region."},
        "date_column": {"type": "string", "description": "When each row happened, for example the order date."},
        "units_column": {"type": "string", "description": "Numeric quantity sold, for the price and volume lens."},
        "cost_column": {"type": "string", "description": "Numeric cost of the same rows, for the margin lens. Use a revenue column as value_column when you give cost_column."},
        "end_date_column": {"type": "string", "description": "A second date such as the ship date, for the speed lens."}}},
}