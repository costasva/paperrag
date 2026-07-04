"""Paper-RAG dev front-end. Run:

    uv run streamlit run app.py

Two pages:
  - Search : inspect what hybrid retrieval returns (scores, ranks, metadata, crops).
  - Answer : close the RAG loop — feed the top-k chunks to Claude Sonnet for a
             grounded, cited answer.

Both share the config selector + live fusion sliders in the sidebar.
"""

import streamlit as st

st.set_page_config(page_title="Paper-RAG", layout="wide")

st.navigation([
    st.Page("page_search.py", title="Search", icon="🔍", default=True),
    st.Page("page_answer.py", title="Answer", icon="💬"),
]).run()
