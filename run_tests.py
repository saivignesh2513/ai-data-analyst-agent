"""Scores the agent on the 33-question test set (answers worked out with pandas).

Run:  python run_tests.py
Every question calls the real model, so a full run takes a few minutes and costs a few cents.
"""
import pandas as pd

from agent import run_agent
from tools import figures

df = pd.read_csv("data/sales_data.csv")

tests = [
    # ---- Totals, averages, counts (7) ----
    {"q": "What is the total quantity sold?", "type": "totals",
     "must_have": ["1195"], "chart": False},
    {"q": "What is the average quantity per order?", "type": "totals",
     "must_have": ["3.98"], "chart": False},
    {"q": "What is the average discount percentage?", "type": "totals",
     "must_have_any": ["4.18", "4.2"], "chart": False},
    {"q": "How many orders were for the Furniture category?", "type": "totals",
     "must_have": ["79"], "chart": False},
    {"q": "How many orders had no discount?", "type": "totals",
     "must_have": ["167"], "chart": False},
    {"q": "How many Desk Lamp orders were there?", "type": "totals",
     "must_have": ["47"], "chart": False},
    {"q": "What is the average unit price?", "type": "totals",
     "must_have_any": ["174.97", "175"], "chart": False},

    # ---- Group and filter (5) ----
    {"q": "Which category earned the most revenue?", "type": "group_filter",
     "must_have": ["electronics", "137094"]},
    {"q": "What is the total quantity sold in each region?", "type": "group_filter",
     "must_have": ["326", "324", "268", "253"], "chart": True},
    {"q": "What is the revenue from Standing Desk orders in the North region?", "type": "group_filter",
     "must_have": ["6156"], "chart": False},
    {"q": "What are the top 2 products by revenue in the East region?", "type": "group_filter",
     "must_have": ["laptop pro", "17220", "standing desk", "12555"]},
    {"q": "What is the total revenue from orders with a 15% discount?", "type": "group_filter",
     "must_have": ["29262.1"], "chart": False},

    # ---- Dates (3) ----
    {"q": "Which month had the lowest revenue?", "type": "dates",
     "must_have_any": ["october", "2026-10"], "must_have": ["3828.95"]},
    {"q": "What was the revenue in March 2026?", "type": "dates",
     "must_have": ["8850.65"], "chart": False},
    {"q": "How many months of data does the file cover?", "type": "dates",
     "must_have_any": ["11", "eleven"]},

    # ---- Top/bottom rows and ties (3) ----
    {"q": "Which order had the lowest revenue?", "type": "ties",
     "must_have": ["7.65", "ord-1052", "ord-1154"]},
    {"q": "What are the 3 largest orders in the North region by revenue?", "type": "ties",
     "must_have": ["ord-1236", "9800", "ord-1124", "8400", "ord-1042", "4200"]},
    {"q": "What is the largest quantity in a single order, and how many orders share it?", "type": "ties",
     "must_have": ["45"]},

    # ---- Should refuse (5) ----
    {"q": "What was the total profit?", "type": "refuse",
     "must_have_any": ["no profit", "not found", "can't", "cannot", "doesn't", "does not", "isn't", "not available"],
     "chart": False},
    {"q": "What was the customer churn rate?", "type": "refuse",
     "must_have_any": ["no churn", "not found", "can't", "cannot", "doesn't", "does not", "isn't", "not available"],
     "chart": False},
    {"q": "What was the revenue in December 2026?", "type": "refuse",
     "must_have_any": ["november", "no data", "no orders", "not include", "doesn't", "does not", "no december"],
     "chart": False},
    {"q": "Which salesperson sold the most?", "type": "refuse",
     "must_have_any": ["no salesperson", "not found", "can't", "cannot", "doesn't", "does not", "isn't", "no column"],
     "chart": False},
    {"q": "What are the inventory days?", "type": "refuse",
     "must_have_any": ["no inventory", "not found", "can't", "cannot", "doesn't", "does not", "isn't", "not available"],
     "chart": False},

    # ---- Messy input (2) ----
    {"q": "Show revenue by product for Westt", "type": "messy",
     "must_have": ["24780", "west"]},
    {"q": "wich regoin earned the most revenue", "type": "messy",
     "must_have": ["east", "59454"]},

    # ---- Missing data (2) ----
    {"q": "How many orders have no region recorded?", "type": "missing",
     "must_have_any": ["6", "six"], "must_have": ["region"]},
    {"q": "What is the total revenue of orders with no recorded region?", "type": "missing",
     "must_have": ["880.45"], "chart": False},

    # ---- Chart / no-chart decisions (4) ----
    {"q": "Show revenue by category", "type": "chart",
     "must_have": ["137094", "65123.4", "4378.95"], "chart": True},
    {"q": "How did revenue change over the months?", "type": "chart",
     "must_have": ["29259.55", "3828.95"], "chart": True},
    {"q": "How many orders were there in total?", "type": "chart",
     "must_have": ["300"], "chart": False},
    {"q": "What was the average revenue per order?", "type": "chart",
     "must_have": ["688.65"], "chart": False},

    # ---- Ratios (2) ----
    {"q": "What is the average revenue per unit sold by region?", "type": "ratio",
     "must_have": ["193.94", "186.52", "182.37", "145.36", "36.69"]},
    {"q": "What is the overall revenue per unit sold?", "type": "ratio",
     "must_have": ["172.88"], "chart": False},
]

total_tests = len(tests)
assert total_tests == 33

figures.clear()
passed = 0
group_scores = {}

for i, test in enumerate(tests, 1):
    before_charts = len(figures)
    answer = run_agent(test["q"], df, verbose=False)
    made_chart = len(figures) > before_charts
    norm = answer.lower().replace(",", "").replace("*", "")

    reasons = []
    missing_all = [s for s in test.get("must_have", []) if s not in norm]
    if missing_all:
        reasons.append(f"Missing required: {missing_all}")

    any_list = test.get("must_have_any", [])
    if any_list and not any(s in norm for s in any_list):
        reasons.append(f"Missing any of: {any_list}")

    forbidden = [s for s in test.get("must_not_have", []) if s in norm]
    if forbidden:
        reasons.append(f"Found forbidden: {forbidden}")

    expected_chart = test.get("chart")
    if expected_chart is True and not made_chart:
        reasons.append("Expected a chart, but none was created")
    elif expected_chart is False and made_chart:
        reasons.append("Expected no chart, but a chart was created")

    ok = len(reasons) == 0
    t_type = test["type"]
    group_scores.setdefault(t_type, [0, 0])
    group_scores[t_type][1] += 1
    if ok:
        passed += 1
        group_scores[t_type][0] += 1

    print(f"[{i:02d}/{total_tests}] [{'PASS' if ok else 'FAIL'}] ({t_type}) Q: {test['q']}")
    if not ok:
        for r in reasons:
            print(f"   -> {r}")
        print(f"   -> Agent answer: {answer}")

print("\n" + "=" * 50)
print(f"TOTAL SCORE: {passed}/{total_tests} ({passed/total_tests:.0%})")
print("-" * 50)
for grp, (p, tot) in group_scores.items():
    print(f"  {grp:<14}: {p}/{tot}")
