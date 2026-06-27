"""Dev front-end for inspecting retrieval. Run:

    uv run streamlit run app.py

Pick a config, type a query, and see the fused results with scores, the
per-retriever ranks, full chunk metadata, the figure/equation crop (when the
chunk is an image), and a link to the source paper on arXiv.

Config selection rebuilds the indexes (cached). Fusion knobs (rrf_k, weights,
top_k) are live sliders — they don't require a rebuild, so you can tune fusion
and re-search instantly.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import streamlit as st

from paperrag.config import CONFIG_DIR, load_config
from paperrag.retrieve import HybridRetriever

EXTRACTED = Path("extracted")

st.set_page_config(page_title="Paper-RAG retrieval", layout="wide")


@st.cache_resource(show_spinner="Building indexes…")
def get_retriever(config_name: str) -> HybridRetriever:
    """Cached per config — indexes (BM25 + vectors) built once."""
    return HybridRetriever.build(load_config(config_name))


def arxiv_id(paper_id: str) -> str | None:
    m = re.match(r"(\d+\.\d+(?:v\d+)?)", paper_id)
    return m.group(1) if m else None


# --- sidebar: config + live fusion controls ----------------------------------
configs = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))
st.sidebar.header("Config")
config_name = st.sidebar.selectbox("Experiment config", configs,
                                   index=configs.index("baseline") if "baseline" in configs else 0)
base = load_config(config_name)

st.sidebar.header("Fusion (live — no rebuild)")
rrf_k = st.sidebar.slider("rrf_k", 1, 120, base.rrf_k)
bm25_w = st.sidebar.slider("bm25_weight", 0.0, 3.0, float(base.bm25_weight), 0.1)
vec_w = st.sidebar.slider("vector_weight", 0.0, 3.0, float(base.vector_weight), 0.1)
top_k = st.sidebar.slider("final_top_k", 1, 30, base.final_top_k)
st.sidebar.caption(f"chunker: `{base.chunker}` · embed: `{base.embed_model}`")

# --- main: query -------------------------------------------------------------
st.title("Paper-RAG — retrieval inspector")
query = st.text_input("Query", placeholder="e.g. How is RAG evaluated without reference answers?")

if query:
    retriever = get_retriever(config_name)
    # Fusion params don't affect the indexes, so override them in place per search.
    retriever.config = replace(base, rrf_k=rrf_k, bm25_weight=bm25_w,
                               vector_weight=vec_w, final_top_k=top_k)
    results = retriever.search(query)
    st.caption(f"{len(results)} results · config `{config_name}` · "
               f"rrf_k={rrf_k}, bm25×{bm25_w}, vec×{vec_w}")

    for i, r in enumerate(results, start=1):
        c = r.chunk
        aid = arxiv_id(c.paper_id)
        b = f"#{r.bm25_rank}" if r.bm25_rank else "—"
        v = f"#{r.vector_rank}" if r.vector_rank else "—"
        title = c.meta.get("title", c.paper_id)

        with st.container(border=True):
            head, meta = st.columns([3, 2])
            with head:
                st.markdown(f"**{i}. {title}**")
                st.caption(f"§{c.section or '—'}  ·  {'/'.join(c.types)}")
            with meta:
                st.markdown(
                    f"score **{r.score:.4f}**  ·  bm25 {b} · vec {v}  \n"
                    f"pages {c.pages or '—'}  ·  `{c.paper_id[:22]}`"
                )
                if aid:
                    st.markdown(f"[abstract](https://arxiv.org/abs/{aid}) · "
                                f"[pdf](https://arxiv.org/pdf/{aid})")

            # Show the crop for figure/equation chunks.
            for crop in c.meta.get("crops", []):
                p = EXTRACTED / c.paper_id / crop
                if p.exists():
                    st.image(str(p), caption=crop, width=460)

            with st.expander("chunk text"):
                st.text(c.raw_text)
            st.caption(f"blocks: {', '.join(c.block_ids)}")
else:
    st.info("Enter a query above. Tune the fusion sliders on the left and re-search "
            "to see how RRF weighting changes the ranking.")
