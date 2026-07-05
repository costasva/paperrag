# Paper-RAG

Paper-RAG turns a folder of academic-paper PDFs into two things:

1. **A browsable knowledge base** — each paper is extracted (text + figures +
   equations), its figures/equations are captioned by a vision model, and it gets
   a ~one-page LLM summary. A collection-level overview then clusters the papers by
   theme, and a static **website** ties it together: an overview that cites papers
   as `[n]`, a numbered paper table, and one summary page per paper.
2. **A hybrid RAG retrieval system** — the same extracted content is chunked and
   indexed for **BM25 + dense-vector** search, fused with Reciprocal Rank Fusion.
   A config-driven eval harness scores retrieval quality, and a Streamlit UI lets
   you inspect results and get grounded, cited answers.

Papers are organized into independent **collections** (e.g. one per research
area), each self-contained under `collections/<name>/`. The processing pipeline is
a sequence of small, resumable steps — you can run the whole thing over a
collection or target a single document at any stage.

**Tech:** docling (PDF extraction) · Claude (figure/equation captions, summaries,
eval questions, answers) · OpenAI embeddings + `bm25s` (retrieval) · Streamlit (UI).

---

# Pipeline guide

End-to-end steps to take a folder of PDFs and produce (a) per-paper + collection
**summaries and a website**, and (b) the **RAG retrieval data** (chunks, indexes,
eval). Every command runs through `uv`.

## Concepts

- **Collection** — an independent corpus of papers. All its data lives under
  `collections/<name>/`:
  ```
  collections/<name>/
    papers/            source PDFs
    extracted/<stem>/  docling output: document.md, manifest.json, text/, pages/,
                       figures/, equations/, descriptions.json, summary.md
    eval/queries.jsonl synthetic gold set (per corpus)
    runs/              chunk dumps, embedding cache, eval metrics, leaderboard
    summary.md         collection overview (cites papers as [n])
    summary_index.json [n] -> {stem, title} mapping for the website
    site/              generated static website
  ```
  Everything under `collections/` is git-ignored (large/regenerable). Experiment
  **configs** are shared and tracked in `config/experiments/*.yaml`.

- **Selecting a collection** — every data command takes `-c/--collection <name>`.
  Omit it to use `$PAPERRAG_COLLECTION`, or the default `arxiv-rag`.
  - `uv run -m paperrag.cli collections` — list collections
  - `uv run -m paperrag.cli configs` — list experiment configs

- **`<stem>`** — a paper's folder name under `extracted/`, i.e. the PDF filename
  without `.pdf` (e.g. `GT2026-174656`).

### Prerequisites

- `uv` installed; run everything from the repo root.
- A `.env` file in the repo root with:
  ```
  ANTHROPIC_API_KEY=...   # VLM captions, summaries, eval gold set
  OPENAI_API_KEY=...      # embeddings (RAG)
  ```

---

## Part A — Summaries + website

Pipeline: **PDFs → extract → describe → summarize → build site.**
Each step is resumable/idempotent (skips work already done; use `--force` /
`--dry-run` where noted). Cost-bearing (LLM/API) steps are marked 💲.

### A1. Get PDFs into the collection

Either drop PDFs directly into `collections/<name>/papers/`, or download from
arXiv:

```bash
# All: search arXiv and download N PDFs
uv run download_papers.py "retrieval augmented generation" -n 10 -c arxiv-rag

# Single: just place one file
cp mypaper.pdf collections/IGTI/papers/
```

### A2. Extract (docling) — text, figure/equation crops, page renders

```bash
# All PDFs in the collection (skips already-extracted; reuses one converter)
uv run extract_all.py -c IGTI
uv run extract_all.py -c IGTI --force     # re-extract everything

# Single PDF
uv run extract_paper.py collections/IGTI/papers/GT2026-174656.pdf -c IGTI
```

Produces `collections/IGTI/extracted/<stem>/` with `document.md`, `manifest.json`,
`text/`, `pages/`, `figures/`, `equations/`.

### A3. Describe figures/equations (VLM captions) 💲

Sends each crop + its page render + page text to Claude and writes
`descriptions.json` per paper. Resumable; prints a per-paper + total token report.

```bash
# All papers (equation-heavy corpora: skip equations to save cost)
uv run describe_all.py -c IGTI --skip equation
uv run describe_all.py -c IGTI --dry-run          # estimate cost, no spend

# Single paper
uv run describe_figures.py collections/IGTI/extracted/GT2026-174656 --skip equation
uv run describe_figures.py collections/IGTI/extracted/GT2026-174656 --limit 3   # first 3 crops
uv run describe_figures.py collections/IGTI/extracted/GT2026-174656 --dry-run
```

`--skip {figure,equation}` (repeatable) omits a crop kind entirely.

### A4. Summarize (Claude Sonnet 5) 💲

Per-paper summaries (~1 page each) fold in the figure/equation descriptions, so
**run this after A3 finishes** for a collection (or re-run affected papers with
`--force` once descriptions complete).

```bash
# All papers in the collection
uv run summarize.py papers -c IGTI
uv run summarize.py papers -c IGTI --dry-run       # estimate cost, no spend
uv run summarize.py papers -c IGTI --limit 20      # only first 20 (sorted)

# Single paper (dir path, exact stem, or a unique substring of the stem)
uv run summarize.py papers -c IGTI --paper GT2026-174656
uv run summarize.py papers -c IGTI --paper 174656 --force

# Collection overview (concatenates the per-paper summaries; writes summary.md
# + summary_index.json). Needs the per-paper summaries to exist first.
uv run summarize.py collection -c IGTI

# Both in sequence
uv run summarize.py all -c IGTI
```

Outputs: `extracted/<stem>/summary.md` (per paper), `summary.md` +
`summary_index.json` (collection).

### A5. Build the website

Pure rendering, no API calls. Consumes A4's outputs.

```bash
uv run build_site.py -c IGTI
open collections/IGTI/site/index.html      # macOS
```

Produces `site/index.html` (overview with clickable `[n]` citations + a numbered
paper table) and `site/papers/<stem>.html` (one page per paper).

> **Numbering caveat:** the `[n]` numbers are assigned over the papers that have a
> summary at collection-summary time. If you add more paper summaries later,
> re-run **A4 `collection` and A5 together** so the citations, table, and links
> stay in lockstep (the `summary_index.json` keeps them consistent).

### Minimal single-document path

To take one new PDF all the way to its own summary page:

```bash
cp newpaper.pdf collections/IGTI/papers/
uv run extract_paper.py collections/IGTI/papers/newpaper.pdf -c IGTI
uv run describe_figures.py collections/IGTI/extracted/newpaper --skip equation
uv run summarize.py papers -c IGTI --paper newpaper
uv run summarize.py collection -c IGTI --force     # refresh overview + numbering
uv run build_site.py -c IGTI                       # rebuild site
```

---

## Part B — RAG retrieval data

Hybrid BM25 + dense-vector retrieval fused with Reciprocal Rank Fusion, driven by
named configs in `config/experiments/`. Requires A2 (extract). A3 (describe) is
recommended so figure/equation content is searchable — without it those blocks are
simply absent. Chunking is always rebuilt; embeddings are cached (content-addressed).

### B1. Chunk (inspect the chunk model)

```bash
uv run -m paperrag.cli chunk baseline -c IGTI
uv run -m paperrag.cli chunk baseline -c IGTI --set chunker=fixed_window --set chunk_params.max_tokens=300
```

### B2. Build indexes (BM25 + embeddings) 💲(embeddings)

```bash
uv run -m paperrag.cli index baseline -c IGTI
uv run -m paperrag.cli index baseline -c IGTI --probe "friction damping" --k 5
```

### B3. Query

```bash
uv run -m paperrag.cli query baseline "how is mistuning modeled in bladed disks?" -c IGTI
```

### B4. Evaluate a config 💲(gold-set generation)

```bash
# One-time: generate the synthetic gold question set (Claude)
uv run -m paperrag.cli gen-eval -c IGTI --n 50

# Score a config against the gold set, then compare configs
uv run -m paperrag.cli eval baseline -c IGTI
uv run -m paperrag.cli eval favor_vector -c IGTI
uv run -m paperrag.cli compare -c IGTI          # leaderboard for this collection
```

Metrics land in `collections/<name>/runs/<config-hash>/metrics.json` and an
append-only `runs/results.jsonl`.

### B5. Dev front-end (Streamlit)

```bash
uv run streamlit run app.py
```

Two pages sharing a sidebar (collection selector + config + live fusion sliders):
- **Search** — inspect retrieved chunks (scores, per-retriever ranks, metadata, crops).
- **Answer** — feed top-k chunks to Claude for a grounded, cited answer.

### Single-config tweaks without editing files

Use `--set key=value` (repeatable) on `chunk`/`index`/`query`/`eval`:

```bash
uv run -m paperrag.cli query baseline "…" -c IGTI --set bm25_weight=0.5 --set rrf_k=40
```

Or copy `config/experiments/baseline.yaml` to a new name and edit it; it shows up
in `configs` and can be evaluated like any other.

---

## Typical full run for a new collection

```bash
# A — corpus + summaries + site
uv run download_papers.py "…query…" -n 20 -c NEW      # or drop PDFs in papers/
uv run extract_all.py            -c NEW
uv run describe_all.py           -c NEW [--skip equation]
uv run summarize.py all          -c NEW
uv run build_site.py             -c NEW

# B — RAG
uv run -m paperrag.cli index    baseline -c NEW
uv run -m paperrag.cli gen-eval          -c NEW --n 50
uv run -m paperrag.cli eval     baseline -c NEW
uv run -m paperrag.cli compare           -c NEW
```

---

## Two Streamlit apps

- **`app.py`** — the local dev front-end (multi-collection selector, no auth, keys
  from `.env`). Run: `uv run streamlit run app.py`.
- **`demo_app.py`** — a deployable demo for Streamlit Community Cloud with a login
  gate and an admin data-upload. Keeps the local app simple.

### Deploying `demo_app.py` on Streamlit Community Cloud

1. **Package a collection** for transfer (excludes PDFs/page renders):
   ```bash
   uv run package_demo.py -c IGTI      # -> paper-rag-demo-IGTI.zip
   ```
2. **Deploy** the repo on Streamlit Community Cloud with `demo_app.py` as the main
   file. Cloud installs from `requirements.txt` (a slim set — no docling/torch).
3. **Set secrets** (app Settings → Secrets), per `.streamlit/secrets.toml.example`:
   ```toml
   OPENAI_API_KEY = "sk-..."
   ANTHROPIC_API_KEY = "sk-ant-..."
   [passwords]
   admin = "..."
   user  = "..."
   ```
4. **Load data**: sign in as `admin`, upload the zip in the sidebar. It's extracted
   into `demo_data/` and becomes the single active corpus (shared by all users).
   `user` accounts get search/answer only, no upload.

Notes:
- API calls originate from Streamlit's servers, so this works even where a local
  network blocks OpenAI. The shipped embedding cache means no bulk re-embedding at
  startup; only per-query embedding + answers hit the APIs.
- Community Cloud's filesystem is **ephemeral** — after the app sleeps/restarts,
  the admin re-uploads the zip.
