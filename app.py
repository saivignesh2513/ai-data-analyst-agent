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
import review_cards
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
    "Demo project. When you upload a file, it is stored on this app's host servers while your session runs, and the parts "
    "of it needed to answer your questions are sent to an AI service. Use public or sample data only, and don't upload "
    "anything confidential or real personal details; to try the privacy section, use a file of made-up names. "
    "The optional Privacy section can mask the columns you choose before anything goes to the AI. It reduces exposure; "
    "it does not guarantee that every personal detail is found. "
    "Figures are calculated with pandas, but check anything important yourself."
)

uploaded = st.file_uploader("Upload a CSV", type="csv", key=f"uploader_{st.session_state['uploader_key']}")
st.caption(f"CSV files only, up to {MAX_FILE_MB} MB and {MAX_ROWS:,} rows.")

if st.button("Or try with sample sales data (fake customers)"):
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
    df = pd.read_csv("data/demo_sales_with_customers.csv")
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
    san_export = st.session_state.get("sanitised")
    info = privacy.export_summary(san_export, history) if san_export is not None else None   # codes and counts only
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
            build_pptx(history, layout, label, privacy=info),
            file_name="session_report.pptx",
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            key="export_pptx",
        )
    else:
        st.download_button(
            "Download as a web page (.html)",
            build_html(history, layout, label, privacy=info),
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
    st.write("Your download is above. Leave a review, it takes only a minute.")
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
    st.markdown(review_cards.reviews_html(reviews), unsafe_allow_html=True)


if df is None:
    show_reviews()


if df is not None:
    st.write(f"{len(df)} rows, {len(df.columns)} columns")
    st.dataframe(df.head(10))

    # --- Stage 2, Privacy (optional): everything for it sits in one card, so nothing needs scrolling back to ---
    san = st.session_state.get("sanitised")
    asked = bool(st.session_state["history"])
    suggested = privacy.suggest_columns(df)
    with st.container(border=True):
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
        st.caption("Questions: any value you type that sits in a masked column is replaced with its code before it is sent. "
                   "Everything else you type is sent as written.")
        if suggested and not picked and san is None:
            st.caption("Columns whose names look personal: " + ", ".join(str(c) for c in suggested) + ".")
        clicked = st.button("Sanitize selected columns", disabled=asked or not picked, key="sanitize_btn")
        if clicked:
            with st.spinner("Masking, then checking the masked copy with a second, independent detector (Presidio)..."):
                san = privacy.sanitise(df, picked)
                san.coverage = privacy.coverage_estimate(san)
            st.session_state["sanitised"] = san
            st.toast(f"Sanitized: {san.total_items:,} items masked", icon="✅")   # visible wherever the page is scrolled
        if asked:
            st.caption("The columns are locked once a question has been asked. Finish the session to start again.")
        stale = (san is None and bool(picked)) or (san is not None and list(san.columns) != list(picked))
        if stale:
            st.warning("Your column choice has not been applied yet. Click Sanitize, or clear the selection, before asking questions.")
        if san is not None and not stale:
            if not san.lists_loaded:
                st.warning("The name list was not found, so names that are not in a labelled field may not be masked.")
            cov = san.coverage
            line = (f"**Privacy: {san.total_items:,} items masked** ({san.unique_values:,} distinct values) in "
                    f"{', '.join(str(c) for c in san.columns)}. ")
            if cov and cov["coverage"] is not None:
                scope = (f"a random {cov['checked']:,} of {cov['distinct']:,} distinct cell values" if cov["sampled"]
                         else f"all {cov['distinct']:,} distinct cell values")
                line += (f"Estimated coverage **{cov['coverage'] * 100:.1f}%**: {cov['leftovers']:,} possible leftover"
                         f"{'' if cov['leftovers'] == 1 else 's'} flagged by Presidio, an independent detector, in {scope}. "
                         "This is an estimate, not a guarantee.")
            elif cov is None:
                line += "The independent check (Presidio) is not available here, so no coverage estimate is shown."
            st.info(line)
            if cov and cov["examples"]:
                with st.expander("What Presidio flagged as a possible leftover"):
                    st.caption("These are still visible in the masked copy. Many are false alarms, for example a word such as "
                               "\"Gift\" read as a person. Check them yourself.")
                    for column, span in cov["examples"]:
                        st.write(f"- {column}: {span}")
            st.write("**Sanitized copy: this is what the AI sees.**")
            st.dataframe(san.df.head(10))
    send_df = san.df if san is not None and not stale else df

    # --- Stage 3, Ask. De-sanitize sits here because it changes how the answers below are shown. ---
    show_original = False
    render_leak = None
    if san is not None and not stale:
        show_original = st.toggle(
            "De-sanitize: show original names and values on this screen",
            key="desan",
        )
        st.caption("Puts the real values back after the answers have come back from the AI. The AI never sees them.")
        leak_slot = st.empty()

        def render_leak():
            total = len(san.masker.reverse_map)
            with leak_slot.container():
                if san.messages_sent == 0:
                    st.caption(f"Privacy check: after each question, the app tells you how many of your {total:,} masked values the AI "
                               "used, and checks that none of the real names, emails, phone numbers or dates were sent.")
                elif not san.leaked:
                    st.caption(f"✅ Privacy check, whole session: the AI has used {len(san.tokens_used):,} of your {total:,} masked values. "
                               f"None of the real information was sent (we searched all {san.messages_sent} messages).")
                else:
                    st.warning(f"⚠️ Privacy check, whole session: the AI has used {len(san.tokens_used):,} of your {total:,} masked values, "
                               f"but {san.leak_instances} instance{'' if san.leak_instances == 1 else 's'} of {len(san.leaked)} real value"
                               f"{'' if len(san.leaked) == 1 else 's'} were also sent ({', '.join(san.leaked[:10])}). "
                               "This can happen when the same word sits in a column you did not mask.")
        render_leak()

    def leak_note(item):
        """The privacy check for ONE answer, written out plainly and shown under it."""
        leak = item.get("leak")
        if not leak:
            return
        n, total, used = leak["messages"], leak["total"], leak["used"]
        sample = ", ".join(used[:3]) + (", ..." if len(used) > 3 else "")
        head = f"the AI used {len(used):,} of the {total:,} masked values" + (f" ({sample})" if used else "")
        if not leak["found"]:
            st.caption(privacy.escape_tokens(
                f"✅ Privacy check: for this answer {head}. None of the real information was sent (we searched the "
                f"{n} message{'' if n == 1 else 's'} sent to the AI)."))
        else:
            st.warning(privacy.escape_tokens(
                f"⚠️ Privacy check: for this answer {head}, but {leak['instances']} instance{'' if leak['instances'] == 1 else 's'} of "
                f"{len(leak['found'])} real value{'' if len(leak['found']) == 1 else 's'} were also sent: {', '.join(leak['found'][:5])}. "
                "This can happen when the same word sits in a column you did not mask."))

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
            leak_note(item)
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
                    recorder = privacy.RecordingClient() if san is not None else None
                    answer = run_agent(question, send_df, client=recorder, verbose=False, history=past, trace=trace)
                    leak = None
                    if recorder is not None:
                        result = privacy.leak_check(san, recorder.sent)
                        used = privacy.tokens_used(san, recorder.sent)
                        leak = {"found": result["found"], "checked": result["checked"], "messages": len(recorder.sent),
                                "instances": result["instances"], "used": used, "total": len(san.masker.reverse_map)}
                        san.tokens_used |= set(used)
                        san.messages_sent += len(recorder.sent)
                        san.leaked = sorted(set(san.leaked) | set(result["found"]))
                        san.leak_instances += result["instances"]
                        if render_leak is not None:
                            render_leak()
                except Exception as e:
                    print("Agent error:", repr(e))
                    st.error("The demo is temporarily unavailable. Please try again in a little while.")
                    st.stop()
            new_figs = figures[before:]
            for fig in new_figs:
                draw(fig)
            st.write(view(answer))
            leak_note({"leak": leak})
        pngs = []
        for fig in new_figs:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
            pngs.append(buf.getvalue())
        st.session_state["history"].append(
            {"question": question, "answer": answer, "figs": new_figs, "tools": trace, "pngs": pngs, "leak": leak}
        )
        st.session_state["used"] += 1
        if st.session_state["used"] >= MAX_QUESTIONS:
            st.rerun()

    if st.button("End session", key="end_session"):
        st.session_state["ending"] = True
        st.rerun()