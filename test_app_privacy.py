"""Free test for the privacy section of app.py (no AI, no network, fake data only). Run: python test_app_privacy.py

The AI is replaced by a stub that records exactly what the app hands to it, so the test can prove that a masked
column never reaches the agent in its original form. Run it from the project folder."""
import os
import re
import sys
import tempfile

import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT)
import agent  # noqa: E402
import privacy  # noqa: E402

FAKE = pd.DataFrame({
    "customer_name": ["Alicia Marlowe", "Brent Okafor", "Alicia Marlowe", "Cora Venkat"],
    "email": ["alicia.marlowe@example.com", "b.okafor@example.org", "alicia.marlowe@example.com", "cora@example.net"],
    "product": ["Jordan Running Shoes", "Victoria Bitter 24 Pack", "Jordan Running Shoes", "Gift Card"],
    "order_value": [120.5, 33.0, 120.5, 9.99],
})
REAL = ["Alicia", "Marlowe", "Okafor", "Venkat", "alicia.marlowe", "b.okafor", "cora@"]

calls = []


class FakeReal:
    """The AI service, replaced: it only answers. The RecordingClient in front of it records what it was sent."""
    def __init__(self):
        self.messages = self

    def create(self, **kw):
        return "ok"


privacy.real_client_factory = FakeReal
LEAK = {"on": False}


def stub_run_agent(question, df, *args, **kwargs):
    calls.append({"question": question, "data": df.to_csv(index=False), "history": kwargs.get("history")})
    client = kwargs.get("client")
    if client is not None:                       # what the real agent does: send the question and the data to the AI
        body = FAKE.to_csv(index=False) if LEAK["on"] else df.to_csv(index=False)    # LEAK simulates a bug
        client.messages.create(model="m", messages=[{"role": "user", "content": question + "\n" + body}])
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
    FAKE.to_csv(os.path.join(work, "data", "demo_sales_with_customers.csv"), index=False)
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
    toasts = [t.value for t in at.toast] if hasattr(at, "toast") else None      # read before the next rerun clears them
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

    # 3a. the trust numbers
    top = " ".join(i.value for i in at.info)
    res.append(check("the Privacy result sits in the privacy card, after the data notice, not at the top of the page",
                     "Demo project" in at.info[0].value and "Privacy:" in at.info[1].value and "items masked" in top))
    res.append(check("a toast confirms Sanitize wherever the page is scrolled",
                     toasts is None or any("Sanitized:" in t for t in toasts)))
    res.append(check("the coverage estimate is shown, or the page says the independent check is unavailable",
                     "Estimated coverage" in top or "not available here" in top))
    res.append(check("the leak check reports nothing found after a real question",
                     any("Privacy check, whole session: the AI has used" in c.value and "None of the real information was sent" in c.value for c in at.caption)
                     and any("for this answer the AI used" in c.value and "masked values" in c.value and "None of the real information was sent" in c.value for c in at.caption)))
    note = [c.value for c in at.caption if "for this answer the AI used" in c.value][0]
    res.append(check("the per-answer sentence says how many masked values the AI used, with examples of the codes",
                     re.search(r"the AI used 6 of the 6 masked values \(\\\[(EMAIL|NAME)", note) is not None))
    res.append(check("each answer keeps its own leak result in the record", at.session_state["history"][0]["leak"]["found"] == []
                     and at.session_state["history"][0]["leak"]["messages"] == 1))

    # 3c. the export screen builds with the privacy summary and shows its download buttons
    at.button(key="end_session").click().run()
    res.append(check("End session builds the export screen (with the privacy summary) without an error",
                     not at.exception and any("Download" in str(b.label) for b in at.get("download_button"))))
    at = start()
    at.multiselect(key="pii_cols").set_value(["customer_name", "email"]).run()
    at.button(key="sanitize_btn").click().run()
    at.chat_input[0].set_value("Total for Alicia Marlowe?").run()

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

    # 4b. a bug that sends the original data is caught by the leak check
    LEAK["on"] = True
    at = start()
    at.multiselect(key="pii_cols").set_value(["customer_name", "email"]).run()
    at.button(key="sanitize_btn").click().run()
    at.chat_input[0].set_value("Total?").run()
    res.append(check("if original values are sent, the leak check shows a warning", any("Privacy check, whole session:" in w.value and "were also sent" in w.value for w in at.warning)
                     and any("for this answer the AI used" in w.value and "were also sent" in w.value for w in at.warning)))
    LEAK["on"] = False

    # 5. changing the pick after sanitizing (before any question) blocks questions until re-applied
    at = start()
    at.multiselect(key="pii_cols").set_value(["customer_name"]).run()
    at.button(key="sanitize_btn").click().run()
    at.multiselect(key="pii_cols").set_value(["customer_name", "email"]).run()
    res.append(check("a changed pick blocks questions until Sanitize is clicked again", len(at.chat_input) == 0))

    print("ALL PASS" if all(res) else "SOME FAILED")
    raise SystemExit(0 if all(res) else 1)


main()