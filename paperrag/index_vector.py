"""Stage 4 (dense side): exact cosine search over a numpy matrix.

Brute-force is exact and fast at this scale (~hundreds of vectors); an ANN store
(LanceDB/FAISS) would implement this same interface and swap in via config when
the corpus grows. Uniform interface with BM25:
    .query(text, k) -> list[(chunk_id, score)]  (score = cosine similarity).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .chunking import Chunk
from .config import RunConfig
from .embed import DEFAULT_RUNS, embed_chunks, embed_query


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class VectorIndex:
    def __init__(self, matrix: np.ndarray, ids: list[str], config: RunConfig):
        self.M = _l2_normalize(matrix)      # rows pre-normalized
        self.ids = ids
        self.config = config                # carries the embedder for query-time

    @classmethod
    def build(cls, config: RunConfig, chunks: list[Chunk],
              runs: Path = DEFAULT_RUNS) -> "VectorIndex":
        matrix, ids = embed_chunks(config, chunks, runs=runs)
        return cls(matrix, ids, config)

    def query(self, text: str, k: int) -> list[tuple[str, float]]:
        k = min(k, len(self.ids))
        if k == 0:
            return []
        q = embed_query(self.config, text)
        q = q / (np.linalg.norm(q) or 1.0)
        sims = self.M @ q
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[int(i)], float(sims[int(i)])) for i in top]
