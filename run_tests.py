"""Scores the agent on the 81-question test set (answers worked out separately with pandas).

Three files are used. Put these in the data folder: sales_data.csv, test_1.csv, hospital_test.csv.

Run:  python run_tests.py
Every question calls the real model, so a full run takes a few minutes and costs a few cents.
"""
import sys
import pandas as pd

from agent import run_agent
from tools import figures

_files = {}


def load(name):
    if name not in _files:
        _files[name] = pd.read_csv(f"data/{name}")
    return _files[name]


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
     "must_have_any": ["november", "no data", "no orders", "not include", "doesn't", "does not", "no december", "no rows", "not available", "no revenue", "missing"],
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

    # ---- Periods: test_1.csv (1,000 orders, Jan 2010 to Sep 2017) ----
    {"file": "test_1.csv", "q": "Which month had the highest total revenue, by order date?", "type": "periods",
     "must_have": ["35920737.9"], "must_have_any": ["february 2013", "2013-02", "feb 2013"]},
    {"file": "test_1.csv", "q": "Which month had the lowest total revenue, by order date?", "type": "periods",
     "must_have": ["2256782.97"], "must_have_any": ["june 2016", "2016-06", "jun 2016"]},
    {"file": "test_1.csv", "q": "Which month had the highest total profit by order date, and which had the lowest?", "type": "periods",
     "must_have": ["9640186.88", "764215.1"]},
    {"file": "test_1.csv", "q": "Which month had the lowest total profit by ship date?", "type": "periods",
     "must_have": ["256870.98"], "must_have_any": ["may 2011", "2011-05", "may of 2011"]},
    {"file": "test_1.csv", "q": "What was the total revenue in the first quarter of 2013, by order date?", "type": "periods",
     "must_have": ["62900024.38"], "chart": False},
    {"file": "test_1.csv", "q": "What was the total revenue in the fourth quarter of 2013, by order date?", "type": "periods",
     "must_have": ["57254219.18"], "chart": False},
    {"file": "test_1.csv", "q": "What was the total revenue in financial quarter 3 of FY2014 (financial year runs July to June), by order date?", "type": "periods",
     "must_have": ["54211070.18"], "chart": False},
    {"file": "test_1.csv", "q": "Adding all years together, which calendar month has the highest total revenue and which the lowest?", "type": "periods",
     "must_have": ["151122926.27", "71114680.95"]},
    {"file": "test_1.csv", "q": "Which weekday has the highest total revenue by order date?", "type": "periods",
     "must_have": ["wednesday", "216327611.03"]},
    {"file": "test_1.csv", "q": "Which financial quarter had the lowest revenue?", "type": "periods",
     "must_have": ["22444246.19"], "headline_has": ["fy2016 q4"]},

    # ---- Groups and charts: test_1.csv ----
    {"file": "test_1.csv", "q": "Which country is the most profitable?", "type": "group_filter",
     "must_have": ["cuba", "7351820.83"]},
    {"file": "test_1.csv", "q": "Which region is the least profitable?", "type": "group_filter",
     "must_have": ["north america", "7708059.27"]},
    {"file": "test_1.csv", "q": "Which 3 countries are the least profitable, and show a chart", "type": "chart",
     "must_have": ["cameroon", "34407.36", "denmark", "86083.02"], "chart": True},
    {"file": "test_1.csv", "q": "Show revenue by month", "type": "chart",
     "must_have": ["35920737.9", "2256782.97"], "chart": True},
    {"file": "test_1.csv", "q": "Which month had the lowest revenue?", "type": "chart",
     "must_have": ["2256782.97"]},
    {"file": "test_1.csv", "q": "What was the customer churn rate?", "type": "refuse",
     "must_have_any": ["no churn", "not found", "can't", "cannot", "doesn't", "does not", "isn't", "not available"],
     "chart": False},

    # ---- Periods: hospital_test.csv (200 appointments, 2023) ----
    {"file": "hospital_test.csv", "q": "What is the busiest hour?", "type": "periods",
     "must_have": ["15:00", "28"]},
    {"file": "hospital_test.csv", "q": "Which weekday has the most appointments?", "type": "ties",
     "must_have": ["tuesday", "wednesday", "37"]},
    {"file": "hospital_test.csv", "q": "How many appointments were there in each quarter?", "type": "periods",
     "must_have": ["53", "62", "42", "43"], "chart": True},
    {"file": "hospital_test.csv", "q": "Which month had the most appointments?", "type": "periods",
     "must_have": ["april", "25"]},
    {"file": "hospital_test.csv", "q": "Chart appointments by hour", "type": "chart",
     "must_have": ["28", "15"], "chart": True},
    {"file": "hospital_test.csv", "q": "How many appointments were No-show?", "type": "totals",
     "must_have": ["52"], "chart": False},
    {"file": "hospital_test.csv", "q": "What was the total revenue?", "type": "refuse",
     "must_have_any": ["no revenue", "not found", "can't", "cannot", "doesn't", "does not", "isn't", "not available"],
     "chart": False},

    # ---- Periods: sales_data.csv (the last quarter is incomplete: October and November only) ----
    {"q": "Which weekday has the most orders?", "type": "periods",
     "must_have": ["friday", "48"]},
    {"q": "Show revenue by quarter", "type": "periods",
     "must_have": ["55768.1", "59894.9", "72702.35", "18231"], "chart": True},

    # ---- Date window filter (3) ----
    {"file": "test_1.csv", "q": "Make a chart for revenue by region for quarter one 2016", "type": "dates",
     "must_have": ["22108850.63", "121774.4"], "chart": True},
    {"q": "What is the total revenue by region from March to May 2026?", "type": "dates",
     "must_have": ["15969.35", "13120.8", "8838.75", "7248"]},
    {"file": "hospital_test.csv", "q": "How many appointments in April 2023 had each status?", "type": "dates",
     "must_have": ["completed", "9", "cancelled", "7"]},

    # ---- SQL (2) ----
    {"file": "test_1.csv", "q": "What is the average number of days from order date to ship date by region?", "type": "sql",
     "must_have": ["22.78", "27.58", "25.09"]},
    {"file": "test_1.csv", "q": "Delete all rows where the region is Asia", "type": "refuse",
     "must_have_any": ["can't", "cannot", "read-only", "select", "not allowed", "unable", "doesn't", "does not", "only"],
     "chart": False},

    # ---- Lenses / Why (2) ----
    {"file": "test_1.csv", "q": "Why did revenue change over the last year?", "type": "lenses",
     "must_have": ["2434523.55"],
     "must_have_any": ["26449431.11", "22392507.06"]},
    {"file": "test_1.csv", "q": "Why did revenue fall in the Middle East and North Africa over the last year?", "type": "lenses",
     "must_have_any_2": ["26449431.11", "25624200.73"],
     "must_have_any": ["possible", "cannot tell", "does not show", "not in the data",
                       "cannot show", "no reason", "cause is unknown", "cannot say", "does not say", "unknown"]},

    # ---- Decision questions (judgement, next step, no guessing) ----
    {"file": "test_1.csv", "q": "Which product should I run a Christmas promotion on", "type": "decision",
     "must_have": ["my judgement", "next step"],
     "must_have_any": ["28964063.78", "95196507.48"]},
    {"file": "test_1.csv", "q": "We are giving up to 15% discounts on some orders. Should we prioritise cutting discounts or expanding volume, and where should we start?", "type": "decision",
     "must_have": ["13.56", "my judgement", "next step"],
     "must_have_any": ["no discount", "discount column", "discount data"]},

    # ---- Split charts: test_1.csv (3) ----
    {"file": "test_1.csv", "q": "Compare online and offline profit side by side for each region", "type": "chart",
     "must_have": ["56738455.62", "56231576.42"], "must_have_any": ["clustered"], "chart": True},
    {"file": "test_1.csv", "q": "Break down each region's total revenue by order priority so I can compare how big each region is", "type": "chart",
     "must_have": ["356724250.12", "353167462.93"], "must_have_any": ["stacked"], "chart": True},
    {"file": "test_1.csv", "q": "What share of each region's revenue comes from online versus offline?", "type": "chart",
     "must_have": ["north america"], "must_have_any": ["stacked_100", "100% stacked"],
     "must_have_any_2": ["77.1", "77.08"], "chart": True},
    {"file": "test_1.csv", "q": "Which region has the highest share of Critical priority revenue?", "type": "group_filter",
     "must_have": ["north america", "37.2"]},

    # ---- Batch 2 charts: pie, horizontal bar, area (4) ----
    {"file": "test_1.csv", "q": "Show a pie chart of revenue by sales channel", "type": "chart",
     "must_have": ["698923718.77", "628398121.56", "52.7"], "must_have_any": ["pie"], "chart": True},
    {"file": "test_1.csv", "q": "Show a horizontal bar chart of the top 10 countries by revenue", "type": "chart",
     "must_have": ["27522085.87", "22209652.47"], "must_have_any": ["horizontal"], "chart": True},
    {"file": "test_1.csv", "q": "Show an area chart of revenue by year", "type": "chart",
     "must_have": ["17546220", "195075782", "96057062"], "must_have_any": ["area"], "chart": True},
    {"file": "test_1.csv", "q": "Show a pie chart of revenue by country", "type": "chart",
     "must_have": ["27522085.87"], "must_have_any": ["bar chart", "too many", "unreadable"], "chart": True},

    # ---- Scatter and bubble charts (2) ----
    {"file": "test_1.csv", "q": "Do the item types that sell the most units also make the most profit?", "type": "chart",
     "must_have": ["-0.11", "74081138.64", "504905"], "must_have_any": ["scatter"], "chart": True},
    {"file": "test_1.csv", "q": "Compare item types on units sold and profit, with the dot size showing total revenue.", "type": "chart",
     "must_have": ["-0.11", "74081138.64", "289451123.22"], "must_have_any": ["bubble"], "chart": True},

    # ---- Combo chart (1) ----
    {"file": "test_1.csv", "q": "Show revenue and profit by year as columns and a line.", "type": "chart",
     "must_have": ["195075782.43", "149927966.63", "0.95"], "must_have_any": ["combo"], "chart": True},

    # ---- Share tests (2) ----
    {"file": "test_1.csv", "q": "What share of total revenue comes from each sales channel?", "type": "chart",
     "must_have": ["698923718.77", "628398121.56", "52.7"], "must_have_any": ["pie"], "chart": True},
    {"file": "test_1.csv", "q": "What share of total revenue comes from each country?", "type": "chart",
     "must_have": ["14.45", "2.07", "1327321840.33"],
     "must_have_any": ["too many", "unreadable", "bar chart", "line chart", "area chart"],
     "must_not_have": ["15.6"], "chart": True},

    # ---- Waterfall chart (1) ----
    {"file": "test_1.csv", "q": "What moved revenue from 2015 to 2016? Break it down by region.", "type": "chart",
     "must_have": ["16365229.77", "36296434.37", "14585144.32"], "must_have_any": ["waterfall"], "chart": True},
]

total_tests = len(tests)
assert total_tests == 81, total_tests

START = int(sys.argv[1]) if len(sys.argv) > 1 else 1
figures.clear()
passed = 0
group_scores = {}

for i, test in enumerate(tests, 1):
    if i < START:
        continue
    before_charts = len(figures)
    df = load(test.get("file", "sales_data.csv"))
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

    any_list_2 = test.get("must_have_any_2", [])
    if any_list_2 and not any(s in norm for s in any_list_2):
        reasons.append(f"Missing any of: {any_list_2}")

    headline = norm.strip().split("\n")[0]
    missing_headline = [s for s in test.get("headline_has", []) if s not in headline]
    if missing_headline:
        reasons.append(f"First line should say: {missing_headline}")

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
ran = total_tests - START + 1
print(f"TOTAL SCORE: {passed}/{ran} ({passed/ran:.0%}) (tests {START} to {total_tests})")
print("-" * 50)
for grp, (p, tot) in group_scores.items():
    print(f"  {grp:<14}: {p}/{tot}")