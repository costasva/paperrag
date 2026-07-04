"""Stage 5 (retrieval): hybrid BM25 + dense search fused with Reciprocal Rank Fusion.

RRF combines ranked lists using only rank position, not raw scores — so the
incomparable BM25 (~0-5, unbounded) and cosine (~0-1) scales never need
normalizing. A doc at 1-based rank r in a list contributes weight / (rrf_k + r);
its fused score is the sum over the lists it appears in.

.search(query) is the single entry point used by the CLI, eval, and (later)
generation. Results carry full provenance for citation plus per-retriever ranks
for diagnosing the fusion.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .chunking import Chunk
from .collection import Collection, resolve
from .config import RunConfig


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    weights: list[float],
    rrf_k: int,
) -> list[tuple[str, float]]:
    """Fuse ranked id-lists into one ranked (id, score) list, best-first."""
    scores: dict[str, float] = {}
    for ids, weight in zip(ranked_lists, weights):
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + weight / (rrf_k + rank)
    # Sort by fused score desc; tie-break on id for deterministic output.
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class Result:
    chunk_id: str
    score: float
    bm25_rank: int | None      # 1-based rank in BM25 list, or None if absent
    vector_rank: int | None
    chunk: Chunk               # provenance + text for citation/generation


class HybridRetriever:
    def __init__(self, config: RunConfig, bm25, vector, chunks: list[Chunk]):
        self.config = config
        self.bm25 = bm25
        self.vector = vector
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}

    @classmethod
    def build(cls, config: RunConfig,
              collection: Collection | None = None) -> "HybridRetriever":
        from .pipeline import build_indexes
        chunks, bm25, vector = build_indexes(config, collection or resolve())
        return cls(config, bm25, vector, chunks)

    def search(self, query: str) -> list[Result]:
        cfg = self.config
        bm25_ids = [cid for cid, _ in self.bm25.query(query, cfg.bm25_top_k)]
        vector_ids = [cid for cid, _ in self.vector.query(query, cfg.vector_top_k)]

        fused = reciprocal_rank_fusion(
            [bm25_ids, vector_ids],
            [cfg.bm25_weight, cfg.vector_weight],
            cfg.rrf_k,
        )

        bm25_rank = {cid: i for i, cid in enumerate(bm25_ids, start=1)}
        vector_rank = {cid: i for i, cid in enumerate(vector_ids, start=1)}

        results = [
            Result(
                chunk_id=cid,
                score=score,
                bm25_rank=bm25_rank.get(cid),
                vector_rank=vector_rank.get(cid),
                chunk=self.by_id[cid],
            )
            for cid, score in fused[: cfg.final_top_k]
        ]
        return results
