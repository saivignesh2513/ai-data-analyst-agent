"""Free test for the privacy section of app.py (no AI, no network, fake data only). Run: python test_app_privacy.py

The AI is replaced by a stub that records exactly what the app hands to it, so the test can prove that a masked
column never reaches the agent in its original form. Run it from the project folder."""
import os
import sys
import tempfile

import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT)
import agent  # noqa: E402

FAKE = pd.DataFrame({
    "customer_name": ["Alicia Marlowe", "Brent Okafor", "Alicia Marlowe", "Cora Venkat"],
    "email": ["alicia.marlowe@example.com", "b.okafor@example.org", "alicia.marlowe@example.com", "cora@example.net"],
    "product": ["Jordan Running Shoes", "Victoria Bitter 24 Pack", "Jordan Running Shoes", "Gift Card"],
    "order_value": [120.5, 33.0, 120.5, 9.99],
})
REAL = ["Alicia", "Marlowe", "Okafor", "Venkat", "alicia.marlowe", "b.okafor", "cora@"]

calls = []


def stub_run_agent(question, df, *args, **kwargs):
    calls.append({"question": question, "data": df.to_csv(index=False), "history": kwargs.get("history")})
    first = df["customer_name"].iloc[0]                      # a token if the column was masked
    import matplotlib.pyplot as plt
    import tools
    fig, ax = plt.subplots()
    ax.bar([first, "other"], [3, 5])
    tools.figures.append(fig)                                # the app reads new charts from tools.figures
    return "Total for %s is 241.00." % first


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    return ok


def start():
    at = AppTest.from_file(os.path.join(PROJECT, "app.py"), default_timeout=60)
    at.session_state["use_sample"] = True
    return at.run()


def main():
    work = tempfile.mkdtemp()
    os.makedirs(os.path.join(work, "data"))
    FAKE.to_csv(os.path.join(work, "data", "sales_data.csv"), index=False)
    os.chdir(work)
    agent.run_agent = stub_run_agent
    res = []

    at = start()
    res.append(check("the app starts with no exception", not at.exception))
    res.append(check("nothing is picked by default", at.multiselect(key="pii_cols").value == []))
    res.append(check("the Sanitize button is off until a column is picked", at.button(key="sanitize_btn").disabled))

    # 1. not picking anything: the AI gets the original data (opt-in feature)
    at.chat_input[0].set_value("Total for Alicia Marlowe?").run()
    res.append(check("with nothing picked the data goes as it is", len(calls) == 1 and "Alicia Marlowe" in calls[0]["data"]))

    # 2. pick columns, do not click Sanitize: questions are blocked
    at = start()
    at.multiselect(key="pii_cols").set_value(["customer_name", "email"]).run()
    res.append(check("picked but not sanitized: a warning shows", any("not been applied" in w.value for w in at.warning)))
    res.append(check("picked but not sanitized: no question box", len(at.chat_input) == 0))

    # 3. pick, sanitize, ask
    at.button(key="sanitize_btn").click().run()
    res.append(check("after Sanitize the warning is gone and questions are allowed", not at.warning and len(at.chat_input) == 1))
    masked_preview = at.dataframe[-1].value.to_csv()          # the window below the original, as the user sees it
    res.append(check("the masked preview is the last window and shows no real names",
                     "[NAME_" in masked_preview and not any(r in masked_preview for r in REAL)))
    san_df = at.session_state["sanitised"].df
    res.append(check("the masked copy has tokens, product look-alikes untouched", "[NAME_" in san_df["customer_name"][0] and san_df["product"][0] == "Jordan Running Shoes"))
    calls.clear()
    at.chat_input[0].set_value("Total for Alicia Marlowe?").run()
    sent = calls[0]
    res.append(check("the agent received a masked copy", not any(r in sent["data"] for r in REAL)))
    res.append(check("the agent received a masked question", "Alicia" not in sent["question"] and "[NAME_" in sent["question"]))
    hist = at.session_state["history"][0]
    res.append(check("the session record keeps the masked question", "Alicia" not in hist["question"]))

    # 3b. de-sanitize toggle: original values on screen only, the AI is not called again
    n_calls = len(calls)
    res.append(check("answers show tokens while the toggle is off", "\\[NAME\\_0001\\]" in at.chat_message[1].markdown[0].value))
    at.toggle(key="desan").set_value(True).run()
    res.append(check("the toggle puts the real name back in the answer", "Alicia Marlowe" in at.chat_message[1].markdown[0].value))
    res.append(check("the toggle puts the real name back in the question", "Alicia Marlowe" in at.chat_message[0].markdown[0].value))
    res.append(check("the footnote appears and the AI was not called again", any("on your screen only" in c.value for c in at.caption) and len(calls) == n_calls))
    res.append(check("the stored record is still masked after de-sanitizing", "Alicia" not in str(at.session_state["history"][0]["question"]) + at.session_state["history"][0]["answer"]))
    at.toggle(key="desan").set_value(False).run()
    res.append(check("switching it off shows tokens again", "\\[NAME\\_0001\\]" in at.chat_message[1].markdown[0].value))

    res.append(check("the Privacy toggle explanation is a visible line, not a tooltip",
                     any("Puts the real values back" in c.value for c in at.caption) and not at.toggle(key="desan").help))

    # 4. second question: earlier turns sent to the AI are masked too
    calls.clear()
    at.chat_input[0].set_value("And for Brent Okafor?").run()
    past = calls[0]["history"]
    res.append(check("earlier turns sent as history are masked", past and not any(r in str(past) for r in REAL)))
    res.append(check("columns are locked once a question is asked", at.multiselect(key="pii_cols").disabled and at.button(key="sanitize_btn").disabled))

    # 5. changing the pick after sanitizing (before any question) blocks questions until re-applied
    at = start()
    at.multiselect(key="pii_cols").set_value(["customer_name"]).run()
    at.button(key="sanitize_btn").click().run()
    at.multiselect(key="pii_cols").set_value(["customer_name", "email"]).run()
    res.append(check("a changed pick blocks questions until Sanitize is clicked again", len(at.chat_input) == 0))

    print("ALL PASS" if all(res) else "SOME FAILED")
    raise SystemExit(0 if all(res) else 1)


main()