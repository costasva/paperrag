"""Stage orchestration with artifact caching.

Each stage's output is cached under runs/ keyed by the *sub-hash* of the config
fields it depends on — so changing a retrieval-only field never re-chunks, and
changing chunking never forces a re-embed of identical text downstream.

build_chunks() is the only stage wired so far; index/retrieve/eval stages will
hang off the same runs/<hash>/ convention.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .augment import apply_augmenters, apply_block_filters
from .chunking import Chunk, chunkers
from .config import RunConfig
from .corpus import load_corpus

RUNS = Path("runs")


def build_indexes(config: RunConfig, root: Path = Path("extracted")):
    """Build the chunk set and both retrievers. Returns (chunks, bm25, vector)."""
    from .index_bm25 import BM25Index
    from .index_vector import VectorIndex

    chunks = build_chunks(config, root=root)
    bm25 = BM25Index.build(chunks)
    vector = VectorIndex.build(config, chunks)
    return chunks, bm25, vector


def chunks_path(config: RunConfig) -> Path:
    return RUNS / "_chunks" / f"{config.chunk_hash()}.jsonl"


def build_chunks(config: RunConfig, root: Path = Path("extracted")) -> list[Chunk]:
    """Corpus -> filtered blocks -> chunks -> augmented chunks.

    Always rebuilt (chunking is sub-second and has no API cost), so code edits to
    chunkers/filters/augmenters take effect immediately. The expensive stage —
    embeddings — is cached downstream, content-addressed on the chunk text. The
    jsonl is written purely as an inspection dump, not a cache.
    """
    chunker = chunkers.get(config.chunker)
    params = config.chunk_params
    chunks: list[Chunk] = []
    for doc in load_corpus(root):
        blocks = apply_block_filters(doc.blocks, config.block_filters, params)
        for ch in chunker(doc, blocks, params):
            apply_augmenters(ch, config.augmenters, params)
            chunks.append(ch)

    dump = chunks_path(config)
    dump.parent.mkdir(parents=True, exist_ok=True)
    with dump.open("w") as f:
        for ch in chunks:
            f.write(json.dumps(asdict(ch)) + "\n")
    return chunks
