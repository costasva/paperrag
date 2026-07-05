"""Stage 4 (dense side): embedding backends + a disk cache keyed by content_key.

Embeddings cost money and latency, so the whole matrix is cached to
<runs>/_embed/<content_key>.npy (+ an id sidecar), where <runs> is the active
collection's runs dir. The key is content-addressed on the actual chunk texts,
so any change (config or code) that alters chunk text auto-invalidates.

Backends register by name (config field `embedder`). OpenAI is the default;
a local sentence-transformers backend would slot in here with no other changes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .chunking import Chunk, est_tokens
from .config import Registry, RunConfig

load_dotenv()  # OPENAI_API_KEY from .env

embedders = Registry("embedder")
DEFAULT_RUNS = Path("runs")
MAX_CHARS = 30000          # safety cap (~7.5k tokens) under the 8191-token item limit
BATCH_TOKEN_BUDGET = 100_000
PRICE_PER_M = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13}

_client = None


def _openai():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI()
    return _client


def _batches(texts: list[str]):
    """Yield batches under a token budget (and a 2048-item cap)."""
    batch, toks = [], 0
    for t in texts:
        bt = est_tokens(t)
        if batch and (toks + bt > BATCH_TOKEN_BUDGET or len(batch) >= 2048):
            yield batch
            batch, toks = [], 0
        batch.append(t)
        toks += bt
    if batch:
        yield batch


@embedders.register("openai")
def openai_embed(texts: list[str], model: str) -> tuple[np.ndarray, int]:
    client = _openai()
    texts = [t[:MAX_CHARS] for t in texts]
    vecs: list[list[float]] = []
    total = 0
    for batch in _batches(texts):
        resp = client.embeddings.create(model=model, input=batch)
        vecs.extend(d.embedding for d in resp.data)
        total += resp.usage.total_tokens
    return np.array(vecs, dtype=np.float32), total


def embed_query(config: RunConfig, text: str) -> np.ndarray:
    fn = embedders.get(config.embedder)
    mat, _ = fn([text], config.embed_model)
    return mat[0]


def content_key(chunks: list[Chunk], embedder: str, model: str) -> str:
    """Hash the *actual* chunk texts (+ ids, embedder, model).

    Content-addressed: any change to the produced chunk text — whether from a
    config value or a code edit to a chunker/augmenter — yields a new key and
    forces a re-embed. Configs that produce identical text share the cache.
    """
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.id.encode()); h.update(b"\x00")
        h.update(c.text.encode()); h.update(b"\x00")
    h.update(embedder.encode()); h.update(b"\x00")
    h.update(model.encode())
    return h.hexdigest()[:16]


def embed_chunks(config: RunConfig, chunks: list[Chunk],
                 runs: Path = DEFAULT_RUNS,
                 force: bool = False) -> tuple[np.ndarray, list[str]]:
    """Return (matrix [n,d], chunk ids) for a config, building+caching if needed.

    Cache lives under <runs>/_embed so each collection keeps its own vectors.
    """
    embed_dir = runs / "_embed"
    h = content_key(chunks, config.embedder, config.embed_model)
    npy = embed_dir / f"{h}.npy"
    ids_path = embed_dir / f"{h}.ids.json"
    if npy.exists() and ids_path.exists() and not force:
        return np.load(npy), json.loads(ids_path.read_text(encoding="utf-8"))

    ids = [c.id for c in chunks]
    texts = [c.text for c in chunks]
    fn = embedders.get(config.embedder)
    matrix, total = fn(texts, config.embed_model)

    embed_dir.mkdir(parents=True, exist_ok=True)
    np.save(npy, matrix)
    ids_path.write_text(json.dumps(ids), encoding="utf-8")

    price = PRICE_PER_M.get(config.embed_model, 0.0)
    cost = total / 1e6 * price
    print(f"embedded {len(ids)} chunks with {config.embed_model}: "
          f"{total:,} tokens -> ${cost:.4f}  (cached {npy})")
    return matrix, ids
