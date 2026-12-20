import os
import streamlit as st
import pandas as pd

try:
    if "ANTHROPIC_API_KEY" not in os.environ and "ANTHROPIC_API_KEY" in st.secrets:
        os.environ["ANTHROPIC_API_KEY"] = st.secrets["ANTHROPIC_API_KEY"]
except Exception:
    pass

from agent import run_agent
from tools import figures

MAX_QUESTIONS = 10
MAX_ROWS = 50_000
MAX_FILE_MB = 5

st.title("AI Data Analyst")

st.markdown(
    """<style>
    [data-testid="stFileUploaderDropzoneInstructions"] {display: none;}
    </style>""",
    unsafe_allow_html=True,
)

st.info(
    "Demo project. The contents of your file are sent to an AI service to answer your questions. "
    "Use public or sample data only, and don't upload anything confidential or personal. "
    "Figures are calculated with pandas, but check anything important yourself."
)

uploaded = st.file_uploader("Upload a CSV", type="csv")
st.caption(f"CSV files only, up to {MAX_FILE_MB} MB and {MAX_ROWS:,} rows.")

if st.button("Or try with sample sales data"):
    st.session_state["use_sample"] = True

df = None
source = None
if uploaded is not None:
    if uploaded.size > MAX_FILE_MB * 1024 * 1024:
        st.error(
            f"This file is too large ({uploaded.size / 1024 / 1024:.1f} MB). "
            f"The limit is {MAX_FILE_MB} MB."
        )
        st.stop()
    try:
        df = pd.read_csv(uploaded)
    except pd.errors.EmptyDataError:
        st.error("This file is empty. Please upload a CSV that contains data.")
        st.stop()
    except Exception:
        st.error("Couldn't read that file as a CSV. Please check it and try again.")
        st.stop()
    if df.empty:
        st.error("This file has column headings but no rows of data.")
        st.stop()
    if len(df) > MAX_ROWS:
        st.error(f"This file has too many rows. The limit is {MAX_ROWS:,}.")
        st.stop()
    source = f"upload:{uploaded.name}:{uploaded.size}"
elif st.session_state.get("use_sample"):
    df = pd.read_csv("data/sales_data.csv")
    source = "sample"

if source != st.session_state.get("source"):
    st.session_state["history"] = []
    st.session_state["source"] = source

if "history" not in st.session_state:
    st.session_state["history"] = []

if "used" not in st.session_state:
    st.session_state["used"] = 0

if df is not None:
    st.write(f"{len(df)} rows, {len(df.columns)} columns")
    st.dataframe(df.head(10))

    for item in st.session_state["history"]:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            for fig in item["figs"]:
                st.pyplot(fig)
            st.write(item["answer"])

    st.caption(f"Questions used: {st.session_state['used']} of {MAX_QUESTIONS}")
    if st.session_state["used"] >= MAX_QUESTIONS:
        st.info("You've used all your questions for this session.")
        question = None
    else:
        question = st.chat_input("Ask a question about your data")

    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            before = len(figures)
            with st.spinner("Thinking..."):
                try:
                    past = [(h["question"], h["answer"]) for h in st.session_state["history"]]
                    answer = run_agent(question, df, verbose=False, history=past)
                except Exception as e:
                    print("Agent error:", repr(e))
                    st.error("The demo is temporarily unavailable. Please try again in a little while.")
                    st.stop()
            new_figs = figures[before:]
            for fig in new_figs:
                st.pyplot(fig)
            st.write(answer)
        st.session_state["history"].append(
            {"question": question, "answer": answer, "figs": new_figs}
        )
        st.session_state["used"] += 1