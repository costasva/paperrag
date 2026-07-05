"""Paper-RAG demo app — for deployment on Streamlit Community Cloud.

Separate from the local dev app (app.py). Differences:
  - password login (two hardcoded demo accounts, from st.secrets),
  - an admin-only uploader that loads a data zip (produced by package_demo.py)
    and makes it the single active corpus,
  - reads API keys + passwords from st.secrets instead of a .env file.

Uploaded data is extracted into demo_data/ (NOT the repo's collections/), so this
app never touches real local data. On Streamlit Community Cloud the filesystem is
ephemeral: an admin upload lasts for the running container and is shared by all
logged-in users, but must be re-done after the app sleeps/restarts.

Secrets (Community Cloud → app Settings → Secrets, or .streamlit/secrets.toml):

    OPENAI_API_KEY = "sk-..."
    ANTHROPIC_API_KEY = "sk-ant-..."
    [passwords]
    admin = "..."
    user = "..."
"""

from __future__ import annotations

import hmac
import os
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path, PurePosixPath

import streamlit as st

st.set_page_config(page_title="Paper-RAG demo", layout="wide")


def secret(key, default=None):
    """Read a secret, tolerating a completely missing secrets file."""
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


# --- API keys from secrets -> env (before any OpenAI/Anthropic client is built) --
for _k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    _v = secret(_k)
    if _v:
        os.environ.setdefault(_k, str(_v))

# --- point the collection layer at a demo-only data dir, then import helpers ----
DATA_DIR = Path("demo_data")
import paperrag.collection as _pc  # noqa: E402
_pc.COLLECTIONS_DIR = DATA_DIR

from app_common import (ANSWER_MODEL, PRICE_IN, PRICE_OUT,  # noqa: E402
                        get_anthropic, result_card, retrieve)
from paperrag.config import CONFIG_DIR, load_config  # noqa: E402

ADMIN = "admin"
ANSWER_SYSTEM = (
    "You are a research assistant. Answer the user's question using ONLY the "
    "numbered source passages provided — excerpts from academic papers. Cite every "
    "claim with the bracketed source number(s) it draws from, e.g. [2]. If the "
    "sources do not contain enough information to answer, say so explicitly rather "
    "than guessing. Be concise and precise, preferring specifics (names, numbers, "
    "methods) from the sources."
)


# --- auth -----------------------------------------------------------------------

def _valid(user: str, pw: str) -> bool:
    expected = (secret("passwords", {}) or {}).get(user)
    return expected is not None and hmac.compare_digest(str(expected), pw)


def login_gate() -> str:
    """Return the logged-in username, or render the login form and stop."""
    if st.session_state.get("user"):
        return st.session_state["user"]

    st.title("Paper-RAG demo")
    st.caption("Sign in to continue.")
    with st.form("login"):
        user = st.text_input("Username")
        pw = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if _valid(user, pw):
            st.session_state["user"] = user
            st.rerun()
        else:
            st.error("Invalid username or password.")
    if secret("passwords") is None:
        st.info("No credentials configured. Set `[passwords]` in the app secrets.")
    st.stop()


# --- data (single active corpus in demo_data/) ----------------------------------

def active_collection() -> str | None:
    if not DATA_DIR.exists():
        return None
    for d in sorted(DATA_DIR.iterdir()):
        if (d / "extracted").is_dir():
            return d.name
    return None


def load_zip(file) -> None:
    """Replace demo_data/ with the contents of an uploaded package_demo.py zip.

    Archive paths look like 'collections/<name>/...'; the leading 'collections/'
    is stripped so data lands at demo_data/<name>/... (COLLECTIONS_DIR points here).
    """
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(file) as z:
        for member in z.namelist():
            if member.endswith("/"):
                continue
            p = PurePosixPath(member)
            if p.is_absolute() or ".." in p.parts:
                continue  # skip anything trying to escape the target dir
            parts = p.parts[1:] if p.parts and p.parts[0] == "collections" else p.parts
            if not parts:
                continue
            dest = DATA_DIR.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)


def admin_upload_ui() -> None:
    with st.sidebar.expander("📦 Data (admin)", expanded=active_collection() is None):
        up = st.file_uploader("Upload a data zip (package_demo.py)", type="zip")
        if up is not None and st.button("Load into demo", type="primary"):
            with st.spinner("Extracting…"):
                load_zip(up)
                st.cache_resource.clear()   # drop any retriever built on old data
            st.success(f"Loaded: {active_collection()}")
            st.rerun()


# --- controls (full dev: config + fusion sliders; single corpus) ----------------

def controls():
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
    return name, eff


# --- pages ----------------------------------------------------------------------

def search_tab(coll, name, eff):
    query = st.text_input("Query", key="q_search",
                          placeholder="e.g. how is mistuning modeled in bladed disks?")
    if not query:
        st.info("Enter a query. Tune the fusion sliders on the left and re-search.")
        return
    results = retrieve(coll, name, eff, query)
    st.caption(f"{len(results)} results · `{coll}` / `{name}` · "
               f"rrf_k={eff.rrf_k}, bm25×{eff.bm25_weight}, vec×{eff.vector_weight}")
    for i, r in enumerate(results, start=1):
        result_card(i, r, coll)


def answer_tab(coll, name, eff):
    query = st.text_input("Question", key="q_answer",
                          placeholder="e.g. how do these papers handle friction damping?")
    if not st.button("Generate answer", type="primary", disabled=not query):
        st.info("Type a question and click **Generate answer**. The top-k retrieved "
                "chunks become the context; the answer cites them by number.")
        return

    results = retrieve(coll, name, eff, query)
    if not results:
        st.warning("No chunks retrieved for that query.")
        return
    sources = "\n\n".join(
        f"[{i}] {r.chunk.meta.get('title', r.chunk.paper_id)} — §{r.chunk.section or '—'}\n"
        f"{r.chunk.raw_text}" for i, r in enumerate(results, start=1))
    user = (f"Question: {query}\n\nSources:\n\n{sources}\n\n"
            "Answer using only these sources and cite them as [n].")

    st.subheader("Answer")
    client = get_anthropic()
    with client.messages.stream(model=ANSWER_MODEL, max_tokens=1500,
                                system=ANSWER_SYSTEM,
                                messages=[{"role": "user", "content": user}]) as stream:
        st.write_stream(stream.text_stream)
        usage = stream.get_final_message().usage
    cost = usage.input_tokens / 1e6 * PRICE_IN + usage.output_tokens / 1e6 * PRICE_OUT
    st.caption(f"{ANSWER_MODEL} · {usage.input_tokens:,} in / {usage.output_tokens:,} out "
               f"· ${cost:.4f} · {len(results)} context chunks")

    st.subheader(f"Sources ({len(results)})")
    for i, r in enumerate(results, start=1):
        result_card(i, r, coll)


# --- main -----------------------------------------------------------------------

user = login_gate()
is_admin = user == ADMIN

st.sidebar.markdown(f"**{user}**{' · admin' if is_admin else ''}")
if st.sidebar.button("Sign out"):
    st.session_state.clear()
    st.rerun()

if is_admin:
    admin_upload_ui()

coll = active_collection()
if coll is None:
    st.title("Paper-RAG demo")
    if is_admin:
        st.warning("No corpus loaded. Upload a data zip in the sidebar (📦 Data).")
    else:
        st.info("No corpus is loaded yet. Ask the admin to load the demo data.")
    st.stop()

st.title(f"Paper-RAG — {coll}")
name, eff = controls()
tab_search, tab_answer = st.tabs(["🔍 Search", "💬 Answer"])
with tab_search:
    search_tab(coll, name, eff)
with tab_answer:
    answer_tab(coll, name, eff)
