"""Saves and reads visitor reviews using Supabase when configured, falling back to a local CSV file."""
import csv
import os
from datetime import datetime, timezone

import requests

REVIEWS_FILE = "reviews.csv"
FIELDS = ["time_utc", "rating", "comment", "role", "organisation", "show_role", "questions_used", "data", "approved", "verified"]
MAX_COMMENT = 500
MAX_ROLE = 60
TIMEOUT = 10


def clean_text(text, limit):
    """Trim and cap the length of text."""
    return (text or "").strip()[:limit]


def csv_safe(text):
    """Stop text from being read as a spreadsheet formula."""
    if text and text[0] in "=+-@":
        return "'" + text
    return text


def _supabase():
    """Return (url, key) from environment variables, or None if either is missing."""
    url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    key = os.environ.get("SUPABASE_KEY", "").strip()
    if not url or not key:
        return None
    return url, key


def _headers(key, prefer=None):
    """Build Supabase request headers. Only send Authorization Bearer for legacy eyJ keys."""
    headers = {"apikey": key}
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    if prefer:
        headers["Prefer"] = prefer
    return headers


def save_review(rating, comment, role, organisation, show_role, questions_used, data):
    """Add one review. rating is a whole number from 1 to 5; data is 'sample' or 'upload' (never a file name).
    The role and organisation are kept only if show_role is True (the visitor ticked the consent box)."""
    if not isinstance(rating, int) or not 1 <= rating <= 5:
        raise ValueError("rating must be a whole number from 1 to 5")

    row = {
        "rating": rating,
        "comment": clean_text(comment, MAX_COMMENT),
        "role": clean_text(role, MAX_ROLE) if show_role else "",
        "organisation": clean_text(organisation, MAX_ROLE) if show_role else "",
        "show_role": bool(show_role),
        "questions_used": questions_used,
        "data": data,
    }

    sb = _supabase()
    if sb is not None:
        url, key = sb
        resp = requests.post(
            f"{url}/rest/v1/reviews",
            headers=_headers(key, prefer="return=minimal"),
            json=row,
            timeout=TIMEOUT,
        )
        if not resp.ok:
            raise RuntimeError(f"Supabase said {resp.status_code}: {resp.text}")
        return

    new_file = not os.path.exists(REVIEWS_FILE)
    with open(REVIEWS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **row,
            "comment": csv_safe(row["comment"]),
            "role": csv_safe(row["role"]),
            "organisation": csv_safe(row["organisation"]),
            "show_role": "yes" if show_role else "no",
            "approved": "no",
            "verified": "no",
        })


def get_stats():
    """Return (count, average) over all ratings from Supabase, or (0, None) on any error."""
    sb = _supabase()
    if sb is None:
        return (0, None)
    url, key = sb
    try:
        resp = requests.post(
            f"{url}/rest/v1/rpc/review_stats",
            headers=_headers(key),
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            data = data[0] if data else {}
        count = int(data.get("n") or 0)
        avg = data.get("average")
        return (count, float(avg) if avg is not None else None)
    except Exception:
        return (0, None)


def _unguard(text):
    """Undo the leading apostrophe that csv_safe adds, for reviews read back from the local file."""
    return text[1:] if text.startswith("'") and text[1:2] in ("=", "+", "-", "@") else text


def get_public_reviews(limit=10):
    """Reviews that may be shown: approved ones with a comment, newest first.
    Role and organisation are included only if the visitor consented AND the review is marked verified.
    Each item is {"rating": int, "comment": str, "byline": str}. Returns [] on any error."""
    try:
        store = _supabase()
        if store:
            url, key = store
            response = requests.get(
                f"{url}/rest/v1/reviews",
                params={"select": "rating,comment,role,organisation,show_role,verified",
                        "approved": "eq.true", "order": "created_at.desc", "limit": 100},
                headers=_headers(key), timeout=TIMEOUT)
            response.raise_for_status()
            rows = response.json()
        else:
            if not os.path.exists(REVIEWS_FILE):
                return []
            with open(REVIEWS_FILE, newline="", encoding="utf-8") as f:
                rows = [
                    {**r, "rating": int(r["rating"]), "comment": _unguard(r["comment"]),
                     "role": _unguard(r["role"]), "organisation": _unguard(r["organisation"]),
                     "show_role": r["show_role"] == "yes", "verified": r["verified"] == "yes",
                     "approved": r["approved"] == "yes"}
                    for r in csv.DictReader(f)
                ]
                rows = [r for r in rows if r["approved"]][::-1]
        shown = []
        for r in rows:
            comment = clean_text(r.get("comment"), MAX_COMMENT)
            if not comment:
                continue
            byline = ""
            if r.get("show_role") and r.get("verified"):
                byline = ", ".join(p for p in (clean_text(r.get("role"), MAX_ROLE),
                                               clean_text(r.get("organisation"), MAX_ROLE)) if p)
            shown_role = clean_text(r.get("role"), MAX_ROLE) if byline else ""
            shown_org = clean_text(r.get("organisation"), MAX_ROLE) if byline else ""
            shown.append({"rating": int(r["rating"]), "comment": comment, "byline": byline,
                          "role": shown_role, "organisation": shown_org})
        return shown[:limit]
    except Exception as e:
        print("Could not load reviews:", repr(e))
        return []