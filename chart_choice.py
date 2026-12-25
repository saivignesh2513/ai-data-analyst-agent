"""Chart-choice test: does the agent pick the right chart type from the wording of a question?

The expected chart type for every question is written in this file BEFORE the run
(commit this file first, then run it, so the order is on record).

Run:  python chart_choice.py          (all 15 questions)
      python chart_choice.py 4 6      (only questions 4 and 6)
Costs about 15 cents (15 questions). Answers are saved to chart_choice_answers.txt (not committed).
A question passes when the chart type the agent asked for matches "expect".
"none" means the agent should draw no chart at all.
"facts" are figures (pandas-checked, no commas) that the answer should contain; they are reported
separately and do not decide the chart-choice score.
"""
import sys

import pandas as pd

import agent
from tools import figures

# (id, expected chart, question, facts the answer should contain)
QUESTIONS = [
    (1,  "bar",         "What is the total revenue for each region?",
         ["356724250.12", "24961598.94"]),
    (2,  "bar",         "Which 10 countries earned the most total revenue?",
         ["27522085.87", "16011801.84"]),
    (3,  "clustered",   "Compare online and offline profit side by side for each region.",
         ["56738455.62", "56231576.42"]),
    (4,  "stacked",     "For each region, how big is its revenue and what is it made up of by order priority?",
         ["356724250.12", "353167462.93"]),
    (5,  "stacked_100", "What share of each region's revenue comes from online versus offline sales?",
         ["77.1", "34.4"]),
    (6,  "bar",         "Give me each country's percentage of total revenue.",
         ["14.45", "2.07"]),
    (7,  "line",        "How did total revenue change month by month over time?",
         ["35920737.9", "2256782.97"]),
    (8,  "area",        "Show the total volume of revenue year by year.",
         ["195075782.43", "96057062.32"]),
    (9,  "none",        "What was the total profit across the entire file?",
         ["391202611.56"]),
    (10, "none",        "What is the overall revenue per unit sold?",
         ["262.63"]),
    (11, "pie",         "How is our revenue divided between online and offline?",
         ["698923718.77", "628398121.56"]),
    (12, "scatter",     "Is there a relationship between how many units an item type sells and how much profit it makes?",
         ["-0.11"]),
    (13, "bubble",      "Plot item types by units sold and profit, and make the bigger revenue earners bigger on the chart.",
         ["-0.11", "289451123.22"]),
    (14, "combo",       "Show total revenue as columns and total profit as a line by year.",
         ["195075782.43", "58053499.2"]),
    (15, "waterfall",   "What moved total revenue from 2016 to 2017? Break it down by region.",
         ["68065369.42", "23822960.47", "16212805.9", "207"]),
]

df = pd.read_csv("data/test_1.csv")

# Record which chart type the agent asks for, without changing what the tools do.
called = []
_real_run_tool = agent.run_tool


def _recording_run_tool(name, tool_input, frame):
    if name == "make_chart":
        called.append(str(tool_input.get("chart_type", "")).lower())
    return _real_run_tool(name, tool_input, frame)


agent.run_tool = _recording_run_tool

wanted = {int(a) for a in sys.argv[1:]}
results = []
with open("chart_choice_answers.txt", "w", encoding="utf-8") as log:
    for qid, expect, question, facts in QUESTIONS:
        if wanted and qid not in wanted:
            continue
        called.clear()
        before = len(figures)
        answer = agent.run_agent(question, df, verbose=False)
        picked = called[-1] if called else "none"
        ok = picked == expect
        text = answer.replace(",", "")
        facts_found = [f for f in facts if f in text]
        results.append((qid, expect, picked, ok, len(facts_found), len(facts)))
        print(f"[{qid:02d}] {'PASS' if ok else 'FAIL'}  expected {expect:<11} picked {picked:<11} "
              f"facts {len(facts_found)}/{len(facts)}  {question}")
        log.write(f"[{qid:02d}] expected {expect}, picked {picked}\nQ: {question}\n{answer}\n\n{'=' * 60}\n\n")

passed = sum(1 for r in results if r[3])
print("\n" + "=" * 60)
print(f"CHART CHOICE: {passed}/{len(results)} picked the expected chart type")
print(f"FACTS: {sum(r[4] for r in results)}/{sum(r[5] for r in results)} expected figures found")
print("Answers saved to chart_choice_answers.txt")