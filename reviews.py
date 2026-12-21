"""Saves visitor reviews. For now they go to a local file; later they move to a store that survives restarts."""
import csv
import os
from datetime import datetime, timezone

REVIEWS_FILE = "reviews.csv"
FIELDS = ["time_utc", "rating", "comment", "role", "organisation", "show_role", "questions_used", "data", "approved", "verified"]
MAX_COMMENT = 500
MAX_ROLE = 60


def clean_text(text, limit):
    """Trim, cap the length, and stop the text from being read as a spreadsheet formula."""
    text = (text or "").strip()[:limit]
    if text and text[0] in "=+-@":
        text = "'" + text
    return text


def save_review(rating, comment, role, organisation, show_role, questions_used, data):
    """Add one review. rating is a whole number from 1 to 5; data is 'sample' or 'upload' (never a file name).
    The role and organisation are kept only if show_role is True (the visitor ticked the consent box)."""
    if not isinstance(rating, int) or not 1 <= rating <= 5:
        raise ValueError("rating must be a whole number from 1 to 5")
    new_file = not os.path.exists(REVIEWS_FILE)
    with open(REVIEWS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rating": rating,
            "comment": clean_text(comment, MAX_COMMENT),
            "role": clean_text(role, MAX_ROLE) if show_role else "",
            "organisation": clean_text(organisation, MAX_ROLE) if show_role else "",
            "show_role": "yes" if show_role else "no",
            "questions_used": questions_used,
            "data": data,
            "approved": "no",
            "verified": "no",
        })