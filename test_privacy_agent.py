"""Free test: the REAL agent loop and the REAL tools, with a scripted fake AI service that records everything it is sent.

It proves that, with masking on, a file of fake names never sends a real name to the AI, and that the same test
catches the problem when masking is off. No API calls, no cost, fake data only. Run: python test_privacy_agent.py"""
import types

import matplotlib
matplotlib.use("Agg")
import pandas as pd

import agent
import privacy

NAMES = ["Alicia Marlowe", "Brent Okafor", "Cora Venkat", "Dmitri Halvorsen", "Esme Tanaka"]
EMAILS = ["alicia.marlowe@example.com", "b.okafor@example.org", "cora.v@example.net", "d.halvorsen@example.com", "esme.t@example.org"]
REAL = NAMES + EMAILS + ["Marlowe", "Okafor", "Venkat", "Halvorsen", "Tanaka"]


def block_tool(i, name, inputs):
    return types.SimpleNamespace(type="tool_use", id=f"t{i}", name=name, input=inputs)


def block_text(text):
    return types.SimpleNamespace(type="text", text=text)


def reply(stop, *blocks):
    return types.SimpleNamespace(stop_reason=stop, content=list(blocks))


class FakeClient:
    """Returns the scripted replies in order, whatever it is asked, like the model would."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = self

    def create(self, **kwargs):
        return self.replies.pop(0)


def script(top_token):
    return [
        reply("tool_use", block_tool(1, "top_rows", {"sort_column": "order_value", "n": 3})),
        reply("end_turn", block_text(f"The top customer is {top_token}, with the highest total.")),
    ]


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    return ok


def fake_df():
    return pd.DataFrame({"customer_name": NAMES, "email": EMAILS, "order_value": [250.0, 900.5, 120.0, 40.25, 610.0],
                         "region": ["North", "South", "East", "West", "North"]})


def main():
    res = []
    df = fake_df()
    san = privacy.sanitise(df, ["customer_name", "email"])
    top_token = san.df["customer_name"][1]                      # Brent Okafor has the highest total

    # 1. masking ON: the agent works on the masked copy, with a masked question
    recorder = privacy.RecordingClient(FakeClient(script(top_token)))
    question = san.mask_question("Which customer, for example Brent Okafor, has the highest order value?")
    answer = agent.run_agent(question, san.df, client=recorder, verbose=False)
    sent = "\n".join(recorder.sent)
    res.append(check("the real agent loop made 2 requests and the tool result went back to the AI", len(recorder.sent) == 2 and "order_value" in recorder.sent[1] and top_token in recorder.sent[1]))
    res.append(check("masked: no real name, surname or email in anything sent to the AI", not [r for r in REAL if r.lower() in sent.lower()]))
    res.append(check("masked: the codes are what the AI saw", top_token in sent))
    result = privacy.leak_check(san, recorder.sent)
    res.append(check("masked: the leak check finds 0 real values", result["found"] == [] and result["instances"] == 0))
    res.append(check("masked: the answer is restored to the real name for the user", "Brent Okafor" in san.restore(answer)))
    res.append(check("masked: the AI used some masked values", len(privacy.tokens_used(san, recorder.sent)) >= 2))

    # 2. control: masking OFF, the same check must flag it (so a pass above means something)
    recorder2 = privacy.RecordingClient(FakeClient(script("Brent Okafor")))
    agent.run_agent("Which customer has the highest order value?", df, client=recorder2, verbose=False)
    res.append(check("control: with masking off the same test sees real names go out",
                     len(privacy.leak_check(san, recorder2.sent)["found"]) >= 4))

    # 3. the suite wrapper: masks personal-looking columns, records, restores
    seen = {}

    def real_run(question, d, *args, **kwargs):
        seen["df"], seen["question"] = d, question
        c = kwargs["client"]
        c.real = None
        c._real = FakeClient(script(d["customer_name"][1]))
        return agent.run_agent(question, d, verbose=False, client=c)

    runner = privacy.masked_runner(real_run)
    restored = runner("Which customer, for example Brent Okafor, has the highest order value?", fake_df())
    res.append(check("suite wrapper: the agent got masked data and a masked question",
                     "Brent" not in seen["question"] and "Brent" not in seen["df"].to_csv()))
    res.append(check("suite wrapper: the answer is restored", "Brent Okafor" in restored))
    s = runner.stats
    res.append(check("suite wrapper: stats show masked question, 0 real values sent, columns recorded",
                     s["masked_questions"] == 1 and s["real_instances_sent"] == 0 and s["real_values_sent"] == set() and s["messages"] == 2
                     and any("customer_name" in k for k in s["columns"])))
    plain = privacy.masked_runner(lambda q, d, *a, **k: "unchanged")
    res.append(check("suite wrapper: a file with no personal-looking column is passed through untouched",
                     plain("Total?", pd.DataFrame({"region": ["N"], "revenue": [1]})) == "unchanged" and plain.stats["masked_questions"] == 0))
    print("ALL PASS" if all(res) else "SOME FAILED")
    raise SystemExit(0 if all(res) else 1)


main()