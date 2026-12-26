"""Free test for the session record. No API calls, no cost.

A scripted fake client plays the part of the model: it asks for a chart, then writes an answer.
The test checks that what the app would keep (tool name, inputs, result text and the chart as PNG bytes)
matches what pandas says. Run:  python test_record.py
"""
import types

import matplotlib
matplotlib.use("Agg")  # no chart windows when the tests run
import pandas as pd

import agent
import tools


def block_tool(i, name, inputs):
    return types.SimpleNamespace(type="tool_use", id=f"t{i}", name=name, input=inputs)


def block_text(text):
    return types.SimpleNamespace(type="text", text=text)


def reply(stop, *blocks):
    return types.SimpleNamespace(stop_reason=stop, content=list(blocks))


class FakeClient:
    """Returns the scripted replies in order, whatever it is asked."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = self

    def create(self, **kwargs):
        return self.replies.pop(0)


PNG = b"\x89PNG\r\n\x1a\n"


def png_bytes(fig):
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    return buf.getvalue()


def check_agent_trace():
    df = pd.read_csv("data/test_1.csv")
    region = df.groupby("Region")["Total Revenue"].sum().sort_values(ascending=False)
    channel = df.groupby("Sales Channel")["Total Revenue"].sum()

    client = FakeClient([
        reply("tool_use", block_tool(1, "make_chart", {
            "chart_type": "bar", "group_column": "Region", "value_column": "Total Revenue"})),
        reply("end_turn", block_text("Sub-Saharan Africa is highest.")),
        reply("tool_use", block_tool(2, "get_total", {"column": "Total Revenue"})),
        reply("end_turn", block_text("The total is shown.")),
    ])

    # question 1 draws a chart, question 2 does not
    before = len(tools.figures)
    trace1 = []
    answer1 = agent.run_agent("Revenue by region?", df, client=client, verbose=False, trace=trace1)
    figs1 = tools.figures[before:]
    trace2 = []
    answer2 = agent.run_agent("Total revenue?", df, client=client, verbose=False, trace=trace2)

    assert answer1 == "Sub-Saharan Africa is highest." and answer2 == "The total is shown."
    assert len(trace1) == 1 and len(trace2) == 1, (len(trace1), len(trace2))
    t1, t2 = trace1[0], trace2[0]
    assert t1["tool"] == "make_chart" and t1["inputs"]["group_column"] == "Region"
    assert t2["tool"] == "get_total" and t2["inputs"] == {"column": "Total Revenue"}
    assert "Reminder:" not in t1["result"], "the model-only reminder must not be kept in the record"
    top = f"{region.iloc[0]:,.2f}"      # 356,724,250.12
    low = f"{region.iloc[-1]:,.2f}"     # 24,961,598.94
    assert top in t1["result"] and low in t1["result"], "chart table must hold the pandas figures"
    assert f"{df['Total Revenue'].sum():,.2f}" in t2["result"], "total must match pandas"
    assert len(figs1) == 1
    assert png_bytes(figs1[0]).startswith(PNG), "chart must save as a PNG"

    # without trace nothing changes (run_tests.py and chart_choice.py call it this way)
    client2 = FakeClient([reply("end_turn", block_text("No tools needed."))])
    assert agent.run_agent("Hello", df, client=client2, verbose=False) == "No tools needed."
    print("PASS agent trace: figures match pandas, PNG saved, reminder removed, old calls unchanged")


def check_app_record():
    from streamlit.testing.v1 import AppTest

    sample = pd.read_csv("data/sales_data.csv")
    cat = next(c for c in sample.columns if not pd.api.types.is_numeric_dtype(sample[c]) and 3 <= sample[c].nunique() <= 30)
    num = next(c for c in sample.columns if pd.api.types.is_float_dtype(sample[c]))
    expected = sample.groupby(cat)[num].sum().sort_values(ascending=False)

    client = FakeClient([
        reply("tool_use", block_tool(1, "make_chart", {
            "chart_type": "bar", "group_column": cat, "value_column": num})),
        reply("end_turn", block_text("Done.")),
        reply("end_turn", block_text("A second answer with no tools.")),
    ])
    agent.anthropic.Anthropic = lambda *a, **k: client      # app.py calls run_agent without a client

    at = AppTest.from_file("app.py", default_timeout=60)
    at.session_state["use_sample"] = True
    at.run()
    assert not at.exception, at.exception
    for q in ("First question", "Second question"):
        at.chat_input[0].set_value(q).run()
        assert not at.exception, at.exception

    history = at.session_state["history"]
    assert len(history) == 2, len(history)
    first, second = history
    assert [first["question"], second["question"]] == ["First question", "Second question"]
    assert first["answer"] == "Done." and second["answer"] == "A second answer with no tools."
    assert len(first["tools"]) == 1 and first["tools"][0]["tool"] == "make_chart"
    assert f"{expected.iloc[0]:,.2f}" in first["tools"][0]["result"], "record figure must match pandas"
    assert len(first["pngs"]) == 1 and first["pngs"][0].startswith(PNG)
    assert second["tools"] == [] and second["pngs"] == []
    print("PASS app record: 2 questions kept in order with answer, tool table and chart PNG")


def check_export_ui():
    """End Session shows the layout choice with a plain-words note on each, then Finish clears the session."""
    from streamlit.testing.v1 import AppTest

    client = FakeClient([
        reply("end_turn", block_text("East is highest.\n\n- East: 1\n\nNotes: none.")),
    ])
    agent.anthropic.Anthropic = lambda *a, **k: client
    at = AppTest.from_file("app.py", default_timeout=60)
    at.session_state["use_sample"] = True
    at.run()
    at.chat_input[0].set_value("One question").run()
    assert len(at.radio) == 0, "no export choice before the session ends"
    next(b for b in at.button if b.key == "end_session").click().run()
    assert not at.exception, at.exception
    assert at.radio[0].options == ["Executive Brief", "Full Audit Deck"]
    captions = list(at.radio[0].proto.captions)
    assert "presenting or sharing" in captions[0], captions
    assert "checking how each figure was worked out" in captions[1], captions
    assert len(at.get("download_button")) == 1
    assert at.radio[1].options == ["Web page (.html)", "PowerPoint (.pptx)"], at.radio[1].options
    at.radio[1].set_value("PowerPoint (.pptx)").run()
    assert not at.exception, at.exception
    assert len(at.get("download_button")) == 1, "one download button whichever file type is chosen"
    # skip the review, then finish: the download stays available until Finish clears the session
    next(b for b in at.button if b.label == "Skip").click().run()
    assert len(at.get("download_button")) == 1, "download must stay after the review is skipped"
    next(b for b in at.button if b.key == "finish_session").click().run()
    assert not at.exception, at.exception
    assert at.session_state["history"] == [], "Finish must clear the session"
    print("PASS export UI: layout note shown at End Session, download kept until Finish, then cleared")


def check_without_pptx_library():
    """If python-pptx is missing the app must still run and offer the web page download."""
    import sys
    from streamlit.testing.v1 import AppTest

    saved = sys.modules.pop("export_pptx", None)
    sys.modules["export_pptx"] = None          # makes "from export_pptx import ..." raise ImportError
    try:
        client = FakeClient([reply("end_turn", block_text("Fine."))])
        agent.anthropic.Anthropic = lambda *a, **k: client
        at = AppTest.from_file("app.py", default_timeout=60)
        at.session_state["use_sample"] = True
        at.run()
        at.chat_input[0].set_value("One question").run()
        next(b for b in at.button if b.key == "end_session").click().run()
        assert not at.exception, at.exception
        assert len(at.radio) == 1 and len(at.get("download_button")) == 1
    finally:
        if saved is not None:
            sys.modules["export_pptx"] = saved
        else:
            sys.modules.pop("export_pptx", None)
    print("PASS no pptx library: the app still runs and offers the web page download")


if __name__ == "__main__":
    check_agent_trace()
    check_app_record()
    check_export_ui()
    check_without_pptx_library()
    print("ALL PASS")