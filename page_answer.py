"""Answer page — closes the RAG loop: retrieve top-k, then have Claude Sonnet
generate a grounded, cited answer from those chunks only.

Generation is gated behind a button so it only spends tokens on demand (slider
tweaks won't re-trigger the LLM). Uses the same config + fusion controls as the
search page; `top_k` doubles as the number of context chunks fed to Claude.
"""

import streamlit as st

from app_common import (ANSWER_MODEL, PRICE_IN, PRICE_OUT, get_anthropic,
                        result_card, retrieve, sidebar_controls)

SYSTEM = (
    "You are a research assistant. Answer the user's question using ONLY the "
    "numbered source passages provided — excerpts from academic papers on "
    "retrieval-augmented generation. Cite every claim with the bracketed source "
    "number(s) it draws from, e.g. [2]. If the sources do not contain enough "
    "information to answer, say so explicitly rather than guessing. Be concise "
    "and precise, preferring specifics (names, numbers, methods) from the sources."
)

st.title("Ask — grounded answer")

coll, name, eff = sidebar_controls()
query = st.text_input("Question", placeholder="e.g. How does reference-free RAG evaluation work?")
go = st.button("Generate answer", type="primary", disabled=not query)

if go:
    results = retrieve(coll, name, eff, query)
    if not results:
        st.warning("No chunks retrieved for that query.")
        st.stop()

    sources = "\n\n".join(
        f"[{i}] {r.chunk.meta.get('title', r.chunk.paper_id)} — §{r.chunk.section or '—'}\n"
        f"{r.chunk.raw_text}"
        for i, r in enumerate(results, start=1)
    )
    user = (f"Question: {query}\n\nSources:\n\n{sources}\n\n"
            "Answer using only these sources and cite them as [n].")

    st.subheader("Answer")
    client = get_anthropic()
    with client.messages.stream(
        model=ANSWER_MODEL, max_tokens=1500, system=SYSTEM,
        messages=[{"role": "user", "content": user}],
    ) as stream:
        st.write_stream(stream.text_stream)
        usage = stream.get_final_message().usage

    cost = usage.input_tokens / 1e6 * PRICE_IN + usage.output_tokens / 1e6 * PRICE_OUT
    st.caption(f"{ANSWER_MODEL} · {usage.input_tokens:,} in / "
               f"{usage.output_tokens:,} out · ${cost:.4f} · "
               f"collection `{coll}`, config `{name}`, {len(results)} context chunks")

    st.subheader(f"Sources ({len(results)})")
    for i, r in enumerate(results, start=1):
        result_card(i, r, coll)
else:
    st.info("Type a question and click **Generate answer**. The top-k retrieved "
            "chunks (set by the sidebar) become the context; the answer cites them by number.")
