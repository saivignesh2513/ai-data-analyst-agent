import io
import os
import re
import streamlit as st
import pandas as pd

try:
    for name in ("ANTHROPIC_API_KEY", "SUPABASE_URL", "SUPABASE_KEY"):
        if name not in os.environ and name in st.secrets:
            os.environ[name] = st.secrets[name]
except Exception:
    pass

from agent import run_agent
from tools import figures
import privacy
from export_deck import build_html, LAYOUTS
try:
    from export_pptx import build_pptx
    HAVE_PPTX = True
except ImportError:  # the app still works without the PowerPoint library; only the .html download is offered
    HAVE_PPTX = False
from reviews import save_review, get_stats, get_public_reviews, MAX_COMMENT, MAX_ROLE

MAX_QUESTIONS = 10
MAX_ROWS = 50_000
MAX_FILE_MB = 5

st.title("AI Data Analyst")

if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0
if "reviewed" not in st.session_state:
    st.session_state["reviewed"] = False
if "ending" not in st.session_state:
    st.session_state["ending"] = False

if st.session_state.pop("ended", False):
    st.success("Session ended. Thank you. Your file and chat have been cleared from this session.")

st.markdown(
    """<style>
    [data-testid="stFileUploaderDropzoneInstructions"] {display: none;}
    .st-key-end_session button{background:#0044FF;color:#fff;border:none;font-weight:600}
    .st-key-end_session button:hover{background:#2A62FF;color:#fff}
    .st-key-end_session button p{color:#fff}
    </style>""",
    unsafe_allow_html=True,
)

st.info(
    "Demo project. The contents of your file are sent to an AI service to answer your questions. "
    "Use public or sample data only, and don't upload anything confidential or personal. "
    "Figures are calculated with pandas, but check anything important yourself."
)

uploaded = st.file_uploader("Upload a CSV", type="csv", key=f"uploader_{st.session_state['uploader_key']}")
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
    st.session_state.pop("sanitised", None)   # a new file starts with nothing masked and nothing picked
    st.session_state.pop("pii_cols", None)
    st.session_state.pop("desan", None)

if "history" not in st.session_state:
    st.session_state["history"] = []

if "used" not in st.session_state:
    st.session_state["used"] = 0


def export_section(source):
    """Download the session as one web page. Built in memory when shown and never stored."""
    history = st.session_state["history"]
    if not history:
        return
    st.subheader("Download this session")
    layout = st.radio(
        "Choose a layout",
        LAYOUTS,
        captions=[
            "The answers and charts only. Best for presenting or sharing.",
            "The same, plus every tool call with its inputs and results, and any SQL. "
            "Best for checking how each figure was worked out.",
        ],
        key="export_layout",
    )
    label = "Sample sales data" if source == "sample" else "Uploaded CSV file"
    file_format = "Web page (.html)"
    if HAVE_PPTX:
        file_format = st.radio(
            "Choose a file type",
            ["Web page (.html)", "PowerPoint (.pptx)"],
            captions=[
                "One file that opens in any browser and prints to PDF.",
                "An editable PowerPoint file, one slide per question.",
            ],
            key="export_format",
        )
    if file_format == "PowerPoint (.pptx)":
        st.download_button(
            "Download as PowerPoint (.pptx)",
            build_pptx(history, layout, label),
            file_name="session_report.pptx",
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            key="export_pptx",
        )
    else:
        st.download_button(
            "Download as a web page (.html)",
            build_html(history, layout, label),
            file_name="session_report.html",
            mime="text/html",
            key="export_html",
        )
    st.caption(
        "The file is built only from this session and is not stored. "
        "Download it before you finish: the session is cleared afterwards."
    )


def review_form(source):
    st.subheader("How was it?")
    st.caption(
        "Your rating and comment are stored. A comment is shown publicly only if I approve it, "
        "so please don't include personal or confidential details. Nothing from your file is stored. "
        "If you add your role and organisation, they are shown next to your comment only if you tick the box "
        "and I have checked them."
    )
    stars = st.feedback("stars", key="review_stars")
    comment = st.text_area("Comment (optional)", max_chars=MAX_COMMENT, key="review_comment")
    role = st.text_input("Your role (optional), for example Senior analyst", max_chars=MAX_ROLE, key="review_role")
    organisation = st.text_input("Your organisation (optional)", max_chars=MAX_ROLE, key="review_org")
    show_role = st.checkbox(
        "I'm happy for my role and organisation to be shown next to my comment if it is approved.",
        key="review_show_role",
    )
    submit_col, skip_col = st.columns(2)
    if submit_col.button("Submit review"):
        if stars is None:
            st.warning("Please pick a star rating first.")
        else:
            try:
                save_review(stars + 1, comment, role, organisation, show_role, st.session_state["used"],
                            "sample" if source == "sample" else "upload")
            except Exception as e:
                print("Review save error:", repr(e))
                st.error("Sorry, your review could not be saved just now. Please try again in a moment.")
            else:
                st.session_state["reviewed"] = True
                st.rerun()
    if skip_col.button("Skip"):
        st.session_state["reviewed"] = True
        st.rerun()


def end_session():
    st.session_state["history"] = []
    st.session_state["source"] = None
    st.session_state.pop("sanitised", None)
    st.session_state.pop("pii_cols", None)
    st.session_state.pop("desan", None)
    st.session_state["use_sample"] = False
    st.session_state["uploader_key"] += 1
    st.session_state["ending"] = False
    st.session_state["ended"] = True
    st.rerun()


@st.cache_data(ttl=300)
def load_reviews():
    return get_stats(), get_public_reviews()


def plain(text):
    """Make visitor text safe to show: backslash-escape every punctuation mark so Markdown can't act on it."""
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", " ".join(str(text).split()))


def show_reviews():
    (n, average), reviews = load_reviews()
    if not n:
        return
    st.subheader("What people say")
    st.write(f"{'★' * round(average)}{'☆' * (5 - round(average))} {average:.1f} out of 5, from {n} {'rating' if n == 1 else 'ratings'}")
    for r in reviews:
        st.write(f"{'★' * r['rating']}{'☆' * (5 - r['rating'])} {plain(r['comment'])}")
        if r["byline"]:
            st.caption(plain(r["byline"]))


if df is None:
    show_reviews()


if df is not None:
    st.write(f"{len(df)} rows, {len(df.columns)} columns")
    st.dataframe(df.head(10))

    # --- Privacy (optional): the user picks columns, clicks Sanitize, and sees the masked copy the AI will get ---
    san = st.session_state.get("sanitised")
    asked = bool(st.session_state["history"])
    suggested = privacy.suggest_columns(df)
    st.subheader("Privacy (optional)")
    st.caption(
        "If you wish to sanitize personal information before it is sent to the AI, pick the columns below and click Sanitize. "
        "Masked columns can be counted and grouped, not calculated on."
    )
    picked = st.multiselect(
        "Columns that hold personal information",
        list(df.columns),
        key="pii_cols",
        disabled=asked,
        help="Nothing is picked for you. These columns are masked before anything is sent to the AI.",
    )
    if suggested and not picked and san is None:
        st.caption("Columns whose names look personal: " + ", ".join(str(c) for c in suggested) + ".")
    if st.button("Sanitize selected columns", disabled=asked or not picked, key="sanitize_btn"):
        st.session_state["sanitised"] = privacy.sanitise(df, picked)
        san = st.session_state["sanitised"]
    if asked:
        st.caption("The columns are locked once a question has been asked. Finish the session to start again.")
    if san is not None:
        if not san.lists_loaded:
            st.warning("The name list was not found, so names that are not in a labelled field may not be masked.")
        st.write(f"**Sanitized copy: this is what the AI sees.** {san.total_items} items masked in "
                 f"{', '.join(str(c) for c in san.columns)}.")
        st.dataframe(san.df.head(10))
    stale = (san is None and bool(picked)) or (san is not None and list(san.columns) != list(picked))
    if stale:
        st.warning("Your column choice has not been applied yet. Click Sanitize, or clear the selection, before asking questions.")
    send_df = san.df if san is not None and not stale else df

    # De-sanitize: show the original values on this screen only. The AI only ever saw the masked version.
    show_original = False
    if san is not None and not stale:
        show_original = st.toggle(
            "De-sanitize: show original names and values on this screen",
            key="desan",
        )
        st.caption("Puts the real values back after the answers have come back from the AI. The AI never sees them.")

    def view(text):
        if san is None:
            return text
        return san.restore(text) if show_original else privacy.escape_tokens(text)

    def draw(fig):
        st.pyplot(privacy.restore_figure(fig, san.restore) if show_original else fig)

    for item in st.session_state["history"]:
        with st.chat_message("user"):
            st.write(view(item["question"]))
        with st.chat_message("assistant"):
            for fig in item["figs"]:
                draw(fig)
            st.write(view(item["answer"]))
    if show_original:
        st.caption(
            "Original values are put back on your screen only, after the answers came back from the AI. "
            "The AI only ever saw the masked version."
        )

    st.caption(f"Questions used: {st.session_state['used']} of {MAX_QUESTIONS}")
    if st.session_state["ending"]:
        export_section(source)
        if not st.session_state["reviewed"]:
            review_form(source)
            st.stop()
        if st.button("Finish and clear this session", key="finish_session"):
            end_session()
        st.stop()

    if stale:
        question = None
    elif st.session_state["used"] >= MAX_QUESTIONS:
        st.info("You've used all your questions for this session.")
        export_section(source)
        if not st.session_state["reviewed"]:
            review_form(source)
        question = None
    else:
        question = st.chat_input("Ask a question about your data")

    if question:
        if san is not None:
            question = san.mask_question(question)   # a name typed in the question becomes the same token as in the data
        with st.chat_message("user"):
            st.write(view(question))
        with st.chat_message("assistant"):
            before = len(figures)
            trace = []
            with st.spinner("Thinking..."):
                try:
                    past = [(h["question"], h["answer"]) for h in st.session_state["history"]]
                    answer = run_agent(question, send_df, verbose=False, history=past, trace=trace)
                except Exception as e:
                    print("Agent error:", repr(e))
                    st.error("The demo is temporarily unavailable. Please try again in a little while.")
                    st.stop()
            new_figs = figures[before:]
            for fig in new_figs:
                draw(fig)
            st.write(view(answer))
        pngs = []
        for fig in new_figs:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
            pngs.append(buf.getvalue())
        st.session_state["history"].append(
            {"question": question, "answer": answer, "figs": new_figs, "tools": trace, "pngs": pngs}
        )
        st.session_state["used"] += 1
        if st.session_state["used"] >= MAX_QUESTIONS:
            st.rerun()

    if st.button("End session", key="end_session"):
        st.session_state["ending"] = True
        st.rerun()