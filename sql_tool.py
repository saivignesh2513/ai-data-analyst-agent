"""run_sql: lets the agent answer questions the other tools cannot, with one read-only SQL query.

The query runs in a throw-away DuckDB database that holds a copy of the uploaded file as a table called data.
It cannot read other files, change settings or write anything, and it stops after a time and row limit.
The query is always shown to the user.
"""
import re
import threading

import duckdb
import pandas as pd

from tools import parse_dates, date_convention

MAX_ROWS = 200        # most rows one query may return
TIMEOUT_SECONDS = 10  # longest one query may run
MAX_QUERY_CHARS = 2000
DATE_LIKE = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")


def _prepare(df):
    """Copy of the data where date-looking text columns become real dates, read the same way the other tools read them."""
    data = df.copy()
    notes = []
    for col in data.columns:
        if not (data[col].dtype == object or pd.api.types.is_string_dtype(data[col])):
            continue
        text = data[col].dropna().astype(str)
        if len(text) == 0 or not text.str.match(DATE_LIKE).mean() > 0.9:
            continue
        parsed = parse_dates(data[col])
        if parsed.notna().sum() >= 0.9 * len(text):
            data[col] = parsed
            notes.append(f"'{col}' read as dates ({date_convention(df[col])})")
    return data, notes


def run_sql(df, query):
    query = (query or "").strip().rstrip(";").strip()
    if not query:
        return "No query given."
    if len(query) > MAX_QUERY_CHARS:
        return f"The query is too long (limit {MAX_QUERY_CHARS} characters)."
    data, notes = _prepare(df)
    con = duckdb.connect(":memory:", config={"enable_external_access": False, "memory_limit": "512MB", "threads": 1})
    try:
        con.register("data", data)
        con.execute("SET lock_configuration = true")  # the query can no longer change settings
        try:
            statements = con.extract_statements(query)
        except Exception as e:
            return f"The SQL could not be read: {str(e).splitlines()[0]}"
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            return "Only a single SELECT query is allowed. Nothing was run."
        timer = threading.Timer(TIMEOUT_SECONDS, con.interrupt)
        timer.start()
        try:
            cursor = con.execute(query)
            rows = cursor.fetchmany(MAX_ROWS + 1)
            columns = [d[0] for d in cursor.description]
        except duckdb.InterruptException:
            return f"The query took longer than {TIMEOUT_SECONDS} seconds and was stopped."
        except Exception as e:
            return f"The SQL failed: {str(e).splitlines()[0]}"
        finally:
            timer.cancel()
    finally:
        con.close()
    truncated = len(rows) > MAX_ROWS
    result = pd.DataFrame(rows[:MAX_ROWS], columns=columns)
    note = f"SQL that was run on the table data:\n{query}"
    if notes:
        note += "\nDate columns: " + "; ".join(notes) + "."
    if truncated:
        note += f"\nOnly the first {MAX_ROWS} rows are shown."
    result.attrs["note"] = note
    return result


SQL_TOOL = {
    "name": "run_sql",
    "description": (
        "Runs one read-only SQL SELECT query (DuckDB) on the uploaded data, which is a table called data. "
        "Use it only for questions the other tools cannot answer, such as averages of a calculated value, "
        "days between two date columns, filters on several columns at once, or ranking within groups. "
        "Put double quotes around column names that contain spaces, for example \"Order Date\". "
        "Text columns that hold dates are already converted to real dates. "
        "Return a small result (aggregate or LIMIT it); at most 200 rows come back. "
        "Always show the SQL you used in your answer."),
    "input_schema": {"type": "object",
                     "properties": {"query": {"type": "string", "description": "One SELECT query on the table data."}},
                     "required": ["query"]},
}