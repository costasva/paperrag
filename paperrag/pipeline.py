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
from .collection import Collection, resolve
from .config import RunConfig
from .corpus import load_corpus


def build_indexes(config: RunConfig, collection: Collection | None = None):
    """Build the chunk set and both retrievers. Returns (chunks, bm25, vector)."""
    from .index_bm25 import BM25Index
    from .index_vector import VectorIndex

    collection = collection or resolve()
    chunks = build_chunks(config, collection)
    bm25 = BM25Index.build(chunks)
    vector = VectorIndex.build(config, chunks, runs=collection.runs)
    return chunks, bm25, vector


def chunks_path(config: RunConfig, collection: Collection | None = None) -> Path:
    collection = collection or resolve()
    return collection.runs / "_chunks" / f"{config.chunk_hash()}.jsonl"


def build_chunks(config: RunConfig, collection: Collection | None = None) -> list[Chunk]:
    """Corpus -> filtered blocks -> chunks -> augmented chunks.

    Always rebuilt (chunking is sub-second and has no API cost), so code edits to
    chunkers/filters/augmenters take effect immediately. The expensive stage —
    embeddings — is cached downstream, content-addressed on the chunk text. The
    jsonl is written purely as an inspection dump, not a cache.
    """
    collection = collection or resolve()
    chunker = chunkers.get(config.chunker)
    params = config.chunk_params
    chunks: list[Chunk] = []
    for doc in load_corpus(collection.extracted):
        blocks = apply_block_filters(doc.blocks, config.block_filters, params)
        for ch in chunker(doc, blocks, params):
            apply_augmenters(ch, config.augmenters, params)
            chunks.append(ch)

    dump = chunks_path(config, collection)
    dump.parent.mkdir(parents=True, exist_ok=True)
    with dump.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(asdict(ch)) + "\n")
    return chunks
