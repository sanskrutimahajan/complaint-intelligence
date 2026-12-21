"""Complaints desk: the review queue and audit tools a bank's complaints analyst works from.

    make serve       # the routing API, on :8000
    make dashboard   # this app, on :8501 (API_URL points it at the API)

Every page talks to the API through api_client.py; nothing here touches the model or database directly.
"""
import streamlit as st

st.set_page_config(page_title="Complaints desk", layout="wide", initial_sidebar_state="expanded")

pages = st.navigation(
    {
        "Work": [
            st.Page("pages/queue.py", title="Review queue", default=True),
            st.Page("pages/decision.py", title="Decision details"),
            st.Page("pages/route.py", title="Route a complaint"),
        ],
        "Records": [
            st.Page("pages/audit.py", title="Audit log"),
            st.Page("pages/about.py", title="About this model"),
        ],
    }
)
st.sidebar.caption("Complaints desk · routing, risk flags and review for CFPB complaints")
pages.run()
