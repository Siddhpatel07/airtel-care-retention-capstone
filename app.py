"""Part E4: the care console. Run with:  streamlit run app.py
Offline: no key and no network; it uses the retrieval set-up chosen in outputs/rag_choice.json."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Index, answer

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_store():
    """Build the chunk store once, using the configuration selected in rag_choice.json."""
    choice = json.loads((ROOT / "outputs" / "rag_choice.json").read_text(encoding="utf-8"))
    articles = pd.read_csv(ROOT / "data" / "kb_articles.csv")
    return Index(articles, choice["strategy"]), choice


st.title("Airtel care desk")

if "history" not in st.session_state:
    st.session_state.history = []

index, choice = load_store()
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "blocked: " + decision
    else:
        reply = answer(index, question, choice["k"], choice["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "no answer"
        else:
            st.success(reply)
            outcome = "answered"
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("**History**")
for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s  \n*%s*" % (item["question"] or "(empty)", item["outcome"]))
    st.sidebar.divider()