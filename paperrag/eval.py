"""Stage 6 (evaluation): synthetic gold set + retrieval metrics + leaderboard.

Gold set
--------
Questions are generated from *blocks* (the chunk-independent unit), so the gold
set scores any chunking config — a retrieved chunk is relevant if its block_ids
intersect the gold block_ids. Claude gets the paper's title + abstract as
grounding, but is constrained to anchor each question on a detail unique to the
target passage (returned as `key_detail` for inspection / filtering), so the
added context improves naturalness without corrupting the block-level labels.

Metrics (binary relevance via block overlap): recall@{1,3,5,10}, MRR, nDCG@10,
paper-hit@5, plus a per-source-type breakdown so figure/table/equation
retrieval is visible separately.

    uv run -m paperrag.cli gen-eval --n 50      # one-time, Claude cost reported
    uv run -m paperrag.cli eval baseline
    uv run -m paperrag.cli compare
"""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from .config import RunConfig
from .corpus import Document, load_corpus
from .retrieve import HybridRetriever

load_dotenv()

EVAL_MODEL = "claude-sonnet-4-6"
PRICE_IN, PRICE_OUT = 3.00, 15.00  # $/1M, Sonnet 4.6
GOLD_PATH = Path("eval/queries.jsonl")
RUNS = Path("runs")

_SKIP_SECTION = re.compile(r"abstract|reference|bibliograph|acknowledg", re.I)

SYSTEM = (
    "You generate evaluation questions for testing a retrieval system over a "
    "corpus of academic papers about retrieval-augmented generation (RAG). You "
    "receive a paper's title and abstract for CONTEXT ONLY, plus one specific "
    "PASSAGE from that paper. Write ONE question whose answer is found "
    "specifically in the passage. Rules:\n"
    "1. The question must require a concrete detail present in the passage and "
    "must NOT be answerable from the abstract or from general RAG knowledge "
    "alone.\n"
    "2. Standalone phrasing — do NOT write 'in this paper', 'in this passage', "
    "'according to the text', or otherwise reference the source; the asker has "
    "not seen the paper.\n"
    "3. Anchor the question on a unique, concrete detail (a specific method "
    "name, quantity, symbol, dataset, or figure/table content) so that within a "
    "corpus of similar RAG papers this passage is the clear source.\n"
    "4. Do not copy distinctive phrases verbatim; paraphrase naturally.\n"
    "Also return key_detail: a short phrase naming the specific detail the "
    "question hinges on."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "key_detail": {"type": "string"},
    },
    "required": ["question", "key_detail"],
    "additionalProperties": False,
}


# --- gold set generation -----------------------------------------------------

def _abstract(doc: Document) -> str:
    for b in doc.blocks:
        if b.type == "paragraph" and b.section and re.search(r"abstract", b.section, re.I):
            return b.text
    return ""


def _candidates(doc: Document):
    """Substantive, questionable blocks (excludes abstract/refs/short fragments)."""
    out = []
    for b in doc.blocks:
        if b.type == "paragraph":
            if len(b.text.split()) < 25:
                continue
            if b.section and _SKIP_SECTION.search(b.section):
                continue
        elif b.type not in ("table", "figure", "equation"):
            continue
        out.append(b)
    return out


def _select(docs: list[Document], n: int, seed: int):
    rng = random.Random(seed)
    pool = defaultdict(list)  # type -> [(doc, block)]
    for doc in docs:
        for b in _candidates(doc):
            pool[b.type].append((doc, b))
    for v in pool.values():
        rng.shuffle(v)

    quota = {"paragraph": round(n * 0.5), "figure": round(n * 0.2),
             "equation": round(n * 0.15), "table": round(n * 0.15)}
    selected = []
    for t, q in quota.items():
        selected.extend(pool[t][:q])
    # backfill any shortfall (a type with too few blocks) from spare paragraphs
    if len(selected) < n:
        extra = pool["paragraph"][quota["paragraph"]:]
        selected.extend(extra[: n - len(selected)])
    rng.shuffle(selected)
    return selected[:n]


def generate_goldset(root: Path = Path("extracted"), n: int = 50, seed: int = 0,
                     out: Path = GOLD_PATH, force: bool = False) -> None:
    if out.exists() and not force:
        print(f"{out} exists ({sum(1 for _ in out.open())} questions). Use --force to regenerate.")
        return

    docs = load_corpus(root)
    abstracts = {d.paper_id: _abstract(d) for d in docs}
    picks = _select(docs, n, seed)
    client = anthropic.Anthropic()

    items, tok_in, tok_out = [], 0, 0
    for i, (doc, b) in enumerate(picks, start=1):
        user = (f"Paper title: {doc.title}\n\n"
                f"Abstract (context only):\n{abstracts.get(doc.paper_id) or '(none)'}\n\n"
                f"Passage type: {b.type}\nPassage:\n{b.text}\n\n"
                "Write the question and key_detail.")
        resp = client.messages.create(
            model=EVAL_MODEL, max_tokens=400, system=SYSTEM,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        )
        data = json.loads(next(c.text for c in resp.content if c.type == "text"))
        tok_in += resp.usage.input_tokens
        tok_out += resp.usage.output_tokens
        items.append({
            "id": f"q{i:03d}", "paper_id": doc.paper_id, "source_type": b.type,
            "section": b.section, "block_ids": [b.id],
            "question": data["question"], "key_detail": data["key_detail"],
        })
        print(f"  [{i}/{len(picks)}] {b.type:9} {data['question'][:70]}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")

    cost = tok_in / 1e6 * PRICE_IN + tok_out / 1e6 * PRICE_OUT
    print(f"\nWrote {len(items)} questions -> {out}")
    print(f"Token usage: {tok_in:,} in / {tok_out:,} out  ->  ${cost:.4f}")


# --- scoring -----------------------------------------------------------------

def git_state() -> dict:
    """Current commit + whether tracked files have uncommitted changes.

    `dirty` ignores untracked files (scratch like notes.txt); it flags only
    modifications/staged changes to tracked files — i.e. the commit alone does
    not fully reproduce the code that produced this run.
    """
    def _run(args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    try:
        commit = _run(["rev-parse", "HEAD"]) or None
        dirty = bool(_run(["status", "--porcelain", "--untracked-files=no"]))
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": False}


def _log_result(out: dict) -> None:
    """Append-only audit log so re-running a config across code edits keeps history."""
    RUNS.mkdir(parents=True, exist_ok=True)
    line = {
        "evaluated_at": out["evaluated_at"],
        "config": out["config"], "hash": out["hash"],
        "git_commit": out["git"]["commit"], "git_dirty": out["git"]["dirty"],
        "metrics": out["metrics"],
    }
    with (RUNS / "results.jsonl").open("a") as f:
        f.write(json.dumps(line) + "\n")


def _mean(v: list[float]) -> float:
    return sum(v) / len(v) if v else 0.0


def score(config: RunConfig, root: Path = Path("extracted"),
          gold: Path = GOLD_PATH) -> dict:
    if not gold.exists():
        raise FileNotFoundError(f"no gold set at {gold}; run gen-eval first")
    items = [json.loads(l) for l in gold.read_text().splitlines()]

    # Evaluate ranking up to 10 regardless of the config's presentation top_k.
    eval_cfg = replace(config, final_top_k=max(10, config.final_top_k))
    retr = HybridRetriever.build(eval_cfg, root=root)

    Ks = [1, 3, 5, 10]
    agg = {f"recall@{k}": [] for k in Ks}
    agg.update({"mrr": [], "ndcg@10": [], "paper_hit@5": []})
    by_type = defaultdict(lambda: {"recall@5": [], "mrr": []})

    for it in items:
        gold_blocks = set(it["block_ids"])
        results = retr.search(it["question"])
        first = next((i + 1 for i, r in enumerate(results)
                      if set(r.chunk.block_ids) & gold_blocks), None)
        for k in Ks:
            agg[f"recall@{k}"].append(1.0 if first and first <= k else 0.0)
        agg["mrr"].append(1.0 / first if first else 0.0)
        agg["ndcg@10"].append(1.0 / math.log2(first + 1) if first and first <= 10 else 0.0)
        agg["paper_hit@5"].append(
            1.0 if any(r.chunk.paper_id == it["paper_id"] for r in results[:5]) else 0.0)
        bt = by_type[it["source_type"]]
        bt["recall@5"].append(1.0 if first and first <= 5 else 0.0)
        bt["mrr"].append(1.0 / first if first else 0.0)

    out = {
        "config": config.name,
        "hash": config.hash(),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "git": git_state(),
        "n_queries": len(items),
        "metrics": {k: round(_mean(v), 4) for k, v in agg.items()},
        "by_type": {t: {m: round(_mean(vs), 4) for m, vs in d.items()}
                    for t, d in by_type.items()},
        "fingerprint": config.fingerprint(),
    }
    run_dir = RUNS / config.hash()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(out, indent=2, default=str))
    _log_result(out)
    return out


def leaderboard() -> list[dict]:
    rows = []
    for mf in RUNS.glob("*/metrics.json"):
        rows.append(json.loads(mf.read_text()))
    rows.sort(key=lambda r: r["metrics"].get("recall@5", 0), reverse=True)
    return rows
