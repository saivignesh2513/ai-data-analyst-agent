"""Build the 200-row labelled test file for the privacy masker.

Everything here is FAKE: names, emails, phone numbers and dates of birth come from the
Faker library with a fixed seed, so the same file is produced every time.

Needs:  pip install faker
Run:  python masker_testdata.py        (writes next to this script; --out FOLDER writes elsewhere)

It writes two files next to this script:
  masker_test_200.csv     the data a masker is tested on
  masker_test_labels.json what is personal in it, and what only LOOKS personal (the traps)

Label format (one entry per item):
  {"row": 12, "column": "notes", "type": "NAME", "text": "Sarah Nguyen", "start": 5, "end": 17,
   "personal": true}
  personal=true  -> a good masker must hide this text
  personal=false -> a trap: it looks personal but is not, and a good masker must leave it alone
"""
import csv
import json
import os
import random

try:
    from faker import Faker
except ImportError:
    raise SystemExit("This script needs the faker library. Run:  pip install faker")

SEED = 2027
N_ROWS = 200
HERE = os.path.dirname(os.path.abspath(__file__))

fake = Faker("en_AU")
Faker.seed(SEED)
rng = random.Random(SEED)

# Things that LOOK like personal details but are not. A masker that hides these is wrong.
TRAP_PRODUCTS = [
    "Jordan Running Shoes",       # looks like a name
    "Johnson Water Pump",         # looks like a surname
    "Mercedes Brake Pads",        # looks like a first name
    "Victoria Bitter 24 Pack",    # Victoria is a name and a state
    "Sydney Harbour Print",       # a place
    "April Planner 2027",         # a month and a name
    "Grace Desk Lamp",            # looks like a first name
    "Madison Office Chair",       # looks like a first name
    "Laptop Pro",
    "Wireless Mouse",
    "Standing Desk",
    "Monitor 27in",
]
TRAP_CITIES = ["Sydney", "Melbourne", "Brisbane", "Perth", "Adelaide", "Victoria Park", "Jordan Valley"]

NOTE_TEMPLATES = [
    # (template, list of (placeholder, type)) - placeholders are filled with fake values
    ("Customer {NAME} asked for a refund, call back on {PHONE}.", ["NAME", "PHONE"]),
    ("Please email {EMAIL} with the new invoice.", ["EMAIL"]),
    ("Delivery left with {NAME} at reception.", ["NAME"]),
    ("{NAME} (born {DOB}) requested a statement of account.", ["NAME", "DOB"]),
    ("Repeat order, no personal contact needed.", []),
    ("Stock was short, shipped in two parts.", []),
    ("Contact {NAME} on {PHONE} or {EMAIL} before shipping.", ["NAME", "PHONE", "EMAIL"]),
    ("Order placed in April, delivered in May to the Victoria depot.", []),
    ("Invoice 4521309876 paid in full, reference 20270314.", []),
    ("Gift for {NAME}, wrap in blue paper.", ["NAME"]),
]


def make_phone():
    kind = rng.choice(["mobile", "mobile_spaced", "landline", "intl"])
    n = "".join(str(rng.randint(0, 9)) for _ in range(8))
    if kind == "mobile":
        return "04" + str(rng.randint(10, 99)) + n[:6]
    if kind == "mobile_spaced":
        return "04%02d %s %s" % (rng.randint(10, 99), n[:3], n[3:6])
    if kind == "landline":
        return "(0%d) %s %s" % (rng.choice([2, 3, 7, 8]), n[:4], n[4:8])
    return "+61 4%02d %s %s" % (rng.randint(10, 99), n[:3], n[3:6])


def make_dob():
    d = fake.date_of_birth(minimum_age=18, maximum_age=85)
    style = rng.choice(["dmy", "iso", "long"])
    if style == "dmy":
        return d.strftime("%d/%m/%Y")
    if style == "iso":
        return d.strftime("%Y-%m-%d")
    return d.strftime("%d %B %Y").lstrip("0")


def fill(template, kinds, row_idx, labels):
    """Fill a note template with fake values and record exact character positions."""
    values = {"NAME": fake.name(), "PHONE": make_phone(), "EMAIL": fake.email(), "DOB": make_dob()}
    text = template
    spans = []
    # fill left to right so positions stay correct
    while "{" in text:
        start = text.index("{")
        end = text.index("}", start)
        key = text[start + 1:end]
        value = values[key]
        text = text[:start] + value + text[end + 1:]
        spans.append((key, start, start + len(value), value))
    for key, s, e, value in spans:
        labels.append({"row": row_idx, "column": "notes", "type": key, "text": value,
                       "start": s, "end": e, "personal": True})
    return text


def main(out_dir=HERE):
    os.makedirs(out_dir, exist_ok=True)
    rows, labels = [], []
    for i in range(1, N_ROWS + 1):
        name, email, phone, dob = fake.name(), fake.email(), make_phone(), make_dob()
        product = rng.choice(TRAP_PRODUCTS)
        city = rng.choice(TRAP_CITIES)
        template, kinds = rng.choice(NOTE_TEMPLATES)
        notes = fill(template, kinds, i, labels)
        for word in ("April", "Victoria"):          # month and state names inside a note: traps
            if word in notes:
                s = notes.index(word)
                labels.append({"row": i, "column": "notes", "type": "TRAP", "text": word,
                               "start": s, "end": s + len(word), "personal": False})
        order_date = fake.date_between(start_date="-1y", end_date="today").strftime("%d/%m/%Y")
        order_ref = str(rng.randint(10**9, 10**10 - 1))   # 10 digits: looks like a phone number, is not
        rows.append({"row": i, "customer_name": name, "email": email, "phone": phone,
                     "date_of_birth": dob, "city": city, "product": product,
                     "order_date": order_date, "order_ref": order_ref,
                     "order_value": round(rng.uniform(20, 4000), 2), "notes": notes})
        for col, typ, val in (("customer_name", "NAME", name), ("email", "EMAIL", email),
                              ("phone", "PHONE", phone), ("date_of_birth", "DOB", dob)):
            labels.append({"row": i, "column": col, "type": typ, "text": val,
                           "start": 0, "end": len(val), "personal": True})
        # traps: only the ones that are wholly or partly name-like are tracked as "must stay"
        for col, val in (("product", product), ("city", city), ("order_date", order_date),
                         ("order_ref", order_ref)):
            labels.append({"row": i, "column": col, "type": "TRAP", "text": val,
                           "start": 0, "end": len(val), "personal": False})
    with open(os.path.join(out_dir, "masker_test_200.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "masker_test_labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=1)
    personal = sum(1 for x in labels if x["personal"])
    print("wrote %d rows; %d personal items to hide, %d look-alikes to leave alone"
          % (len(rows), personal, len(labels) - personal))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build the fake labelled masker test file.")
    ap.add_argument("--out", default=HERE, help="folder to write the two files into (default: next to this script)")
    main(ap.parse_args().out)