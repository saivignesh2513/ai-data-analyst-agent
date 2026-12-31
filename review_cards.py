"""Builds the 'What people say' section as side-by-side review cards (one HTML string).

Each card: stars top left, the comment under them, then the organisation and the role at the bottom in the
card's own accent colour. Every card has its own colour. Colours are mid-tones with a transparent tint, so they
read on both the light and the dark Streamlit theme. All visitor text is HTML-escaped, so links and
formatting typed into a review are shown as plain text.
"""
from html import escape

# (tint as r,g,b, accent colour for organisation and role)
PALETTE = [
    ("59,130,246", "#3b82f6"),    # blue
    ("34,197,94", "#16a34a"),     # green
    ("168,85,247", "#a855f7"),    # purple
    ("249,115,22", "#ea580c"),    # orange
    ("236,72,153", "#db2777"),    # pink
    ("20,184,166", "#0d9488"),    # teal
]
STAR_COLOUR = "#f59e0b"


def _text(value):
    return escape(" ".join(str(value or "").split()))


def card_html(review, index):
    rgb, accent = PALETTE[index % len(PALETTE)]
    rating = max(0, min(5, int(review.get("rating", 0))))
    stars = "★" * rating + "☆" * (5 - rating)
    org = _text(review.get("organisation"))
    role = _text(review.get("role"))
    if not org and not role and review.get("byline"):
        org = _text(review["byline"])          # older items that only have a combined byline
    parts = [
        f'<div style="background:rgba({rgb},0.14);border:1px solid rgba({rgb},0.40);border-radius:12px;'
        f'padding:16px 18px;display:flex;flex-direction:column;min-height:170px;box-sizing:border-box;">',
        f'<div style="color:{STAR_COLOUR};font-size:1.1rem;letter-spacing:2px;line-height:1.2;">{stars}</div>',
        f'<div style="margin-top:8px;font-size:0.95rem;line-height:1.45;color:inherit;word-break:break-word;">'
        f'{_text(review.get("comment"))}</div>',
        '<div style="margin-top:auto;padding-top:18px;">',
    ]
    if org:
        parts.append(f'<div style="color:{accent};font-weight:700;font-size:1rem;line-height:1.3;">{org}</div>')
    if role:
        parts.append(f'<div style="color:{accent};font-size:0.85rem;line-height:1.3;">{role}</div>')
    parts.append("</div></div>")
    return "".join(parts)


def reviews_html(reviews):
    """The grid of cards. One line, no blank lines, so Markdown leaves it alone."""
    cards = "".join(card_html(r, i) for i, r in enumerate(reviews))
    return ('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));'
            f'gap:14px;margin-top:8px;">{cards}</div>')