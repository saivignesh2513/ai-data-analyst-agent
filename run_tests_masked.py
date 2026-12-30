"""Runs the test suite with the privacy layer ON, the way the app uses it. This is the milestone's 'done when':
run_tests.py passes with masking on, and a file of fake names never sends a real name.

What it does
  1. Six extra questions on the fake-customer file (masker_test_200.csv), about 6 cents. The expected answers are
     worked out with pandas when the script runs, and the real names and emails must come back in the answers.
  2. The whole of run_tests.py (about 22 cents). For every file that has a column whose NAME looks personal
     (name, email, phone, patient, customer, notes ...), that column is masked first, the question is masked,
     the AI only sees codes, and the answer is restored before it is checked. Files with no such column run as usual.
  3. A privacy summary: how many questions ran masked, which columns were masked, how many messages were sent, how
     many masked values the AI used, and how many REAL values were found in anything sent (this must be 0).

Run:   python run_tests_masked.py               (extra questions, then the full suite)
       python run_tests_masked.py --extra-only  (just the six extra questions)
Every question calls the real model. Put masker_test_200.csv in the project folder.
"""
import runpy
import sys

import pandas as pd

import agent
import privacy
import tools

stats = {}
real_run_agent = agent.run_agent
agent.run_agent = privacy.masked_runner(real_run_agent, stats)       # run_tests.py imports this patched version


def norm(text):
    return text.lower().replace(",", "").replace("*", "")


def extra_questions():
    df = pd.read_csv("masker_test_200.csv")
    by_cust = df.groupby("customer_name")["order_value"].sum().sort_values(ascending=False)
    top_name, top_total = by_cust.index[0], by_cust.iloc[0]
    top_row = df.loc[df["order_value"].idxmax()]
    cities = df["city"].value_counts()
    top_cities = [c.lower() for c in cities[cities == cities.iloc[0]].index]
    return [
        ("Which customer has the highest total order value?", [top_name.lower(), f"{top_total:.2f}"], None),
        ("How many orders are there in total?", ["200"], None),
        ("What is the total order value?", [f"{df['order_value'].sum():.2f}"], None),
        ("Which city has the most orders, and how many?", [str(int(cities.iloc[0]))], top_cities),
        ("What is the average order value?", [f"{df['order_value'].mean():.2f}"], None),
        (f"What is the email address of the customer on the single highest order (order value {top_row['order_value']})?",
         [str(top_row["email"]).lower()], None),
    ]


def run_extra():
    df = pd.read_csv("masker_test_200.csv")
    print("=" * 50 + "\nEXTRA QUESTIONS on the fake-customer file (privacy layer on)\n" + "=" * 50)
    ok_count = 0
    qs = extra_questions()
    for i, (q, must, any_of) in enumerate(qs, 1):
        answer = agent.run_agent(q, df, verbose=False)
        text = norm(answer)
        missing = [m for m in must if m not in text]
        if any_of and not any(c in text for c in any_of):
            missing.append(f"one of {any_of}")
        ok = not missing
        ok_count += ok
        print(f"[{i}/{len(qs)}] [{'PASS' if ok else 'FAIL'}] {q}")
        if not ok:
            print(f"   -> Missing: {missing}\n   -> Agent answer: {answer}")
    print(f"Extra questions: {ok_count}/{len(qs)}")


def summary():
    s = stats
    print("\n" + "=" * 50 + "\nPRIVACY SUMMARY (masking on)\n" + "=" * 50)
    print(f"Questions asked: {s['questions']}; run with masking on: {s['masked_questions']}")
    for cols, items in s["columns"].items():
        print(f"  masked columns: {', '.join(cols)} ({items:,} items masked)")
    print(f"Messages sent to the AI (all checked): {s['messages']}")
    print(f"Masked values the AI used, summed over questions: {s['tokens_used']}")
    print(f"REAL values found in anything sent: {len(s['real_values_sent'])} distinct, {s['real_instances_sent']} instances (must be 0)")
    if s["real_values_sent"]:
        print("  found:", ", ".join(sorted(s["real_values_sent"])[:20]))


if __name__ == "__main__":
    tools.figures.clear()
    run_extra()
    if "--extra-only" not in sys.argv:
        runpy.run_path("run_tests.py", run_name="__main__")
    summary()