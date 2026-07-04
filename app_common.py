"""Shared helpers for the Streamlit dev app (search + answer pages).

Keeps the cached retriever, the sidebar controls, and the result-card renderer
in one place so both pages share identical collection/config/fusion controls and
the same @st.cache_resource retriever instance (keyed by collection + config).
"""

from __future__ import annotations

import re
from dataclasses import replace

import streamlit as st

from paperrag.collection import list_collections, resolve
from paperrag.config import CONFIG_DIR, load_config
from paperrag.retrieve import HybridRetriever

ANSWER_MODEL = "claude-sonnet-4-6"
PRICE_IN, PRICE_OUT = 3.00, 15.00  # $/1M tokens, Sonnet 4.6


@st.cache_resource(show_spinner="Building indexes…")
def get_retriever(collection_name: str, config_name: str) -> HybridRetriever:
    """Indexes (BM25 + vectors) built once per (collection, config), shared across pages."""
    return HybridRetriever.build(load_config(config_name), resolve(collection_name))


@st.cache_resource(show_spinner=False)
def get_anthropic():
    from dotenv import load_dotenv
    load_dotenv()
    import anthropic
    return anthropic.Anthropic()


def arxiv_id(paper_id: str) -> str | None:
    m = re.match(r"(\d+\.\d+(?:v\d+)?)", paper_id)
    return m.group(1) if m else None


def sidebar_controls():
    """Render collection + config selectors + live fusion sliders.

    Returns (collection_name, config_name, effective_config). Fusion fields don't
    affect the indexes, so they're applied as an override on the cached retriever
    — no rebuild. Switching collection or config rebuilds (cached).
    """
    collections = list_collections() or [resolve().name]
    st.sidebar.header("Collection")
    coll = st.sidebar.selectbox("Paper collection", collections)

    configs = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))
    st.sidebar.header("Config")
    name = st.sidebar.selectbox(
        "Experiment config", configs,
        index=configs.index("baseline") if "baseline" in configs else 0)
    base = load_config(name)

    st.sidebar.header("Fusion (live — no rebuild)")
    rrf_k = st.sidebar.slider("rrf_k", 1, 120, base.rrf_k)
    bm25_w = st.sidebar.slider("bm25_weight", 0.0, 3.0, float(base.bm25_weight), 0.1)
    vec_w = st.sidebar.slider("vector_weight", 0.0, 3.0, float(base.vector_weight), 0.1)
    top_k = st.sidebar.slider("top_k (results / answer context)", 1, 30, base.final_top_k)
    st.sidebar.caption(f"chunker: `{base.chunker}` · embed: `{base.embed_model}`")

    eff = replace(base, rrf_k=rrf_k, bm25_weight=bm25_w,
                  vector_weight=vec_w, final_top_k=top_k)
    return coll, name, eff


def retrieve(collection_name: str, config_name: str, eff, query: str):
    retriever = get_retriever(collection_name, config_name)
    retriever.config = eff      # fusion override, no rebuild
    return retriever.search(query)


def result_card(label, r, collection_name: str) -> None:
    """Render one retrieval result. `label` is the rank/citation number shown."""
    c = r.chunk
    aid = arxiv_id(c.paper_id)
    b = f"#{r.bm25_rank}" if r.bm25_rank else "—"
    v = f"#{r.vector_rank}" if r.vector_rank else "—"
    title = c.meta.get("title", c.paper_id)

    with st.container(border=True):
        head, meta = st.columns([3, 2])
        with head:
            st.markdown(f"**{label}. {title}**")
            st.caption(f"§{c.section or '—'}  ·  {'/'.join(c.types)}")
        with meta:
            st.markdown(
                f"score **{r.score:.4f}**  ·  bm25 {b} · vec {v}  \n"
                f"pages {c.pages or '—'}  ·  `{c.paper_id[:22]}`")
            if aid:
                st.markdown(f"[abstract](https://arxiv.org/abs/{aid}) · "
                            f"[pdf](https://arxiv.org/pdf/{aid})")

        extracted = resolve(collection_name).extracted
        for crop in c.meta.get("crops", []):
            p = extracted / c.paper_id / crop
            if p.exists():
                st.image(str(p), caption=crop, width=460)

        with st.expander("chunk text"):
            st.text(c.raw_text)
        st.caption(f"blocks: {', '.join(c.block_ids)}")
