"""Search page — inspect what hybrid retrieval returns for a query."""

import streamlit as st

from app_common import result_card, retrieve, sidebar_controls

st.title("Retrieval inspector")

coll, name, eff = sidebar_controls()
query = st.text_input("Query", placeholder="e.g. How is RAG evaluated without reference answers?")

if query:
    results = retrieve(coll, name, eff, query)
    st.caption(f"{len(results)} results · collection `{coll}` · config `{name}` · "
               f"rrf_k={eff.rrf_k}, bm25×{eff.bm25_weight}, vec×{eff.vector_weight}")
    for i, r in enumerate(results, start=1):
        result_card(i, r, coll)
else:
    st.info("Enter a query above. Tune the fusion sliders on the left and re-search "
            "to see how RRF weighting changes the ranking.")
