"""Stage 4 (lexical side): BM25 index over chunk text via bm25s.

Cheap to build (~hundreds of docs), so it's constructed in-process rather than
cached to disk. Uniform interface with the vector index:
    .query(text, k) -> list[(chunk_id, score)]  ranked best-first.
"""

from __future__ import annotations

import bm25s

from .chunking import Chunk


class BM25Index:
    def __init__(self, retriever, ids: list[str]):
        self.retriever = retriever
        self.ids = ids

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "BM25Index":
        ids = [c.id for c in chunks]
        texts = [c.text for c in chunks]
        tokens = bm25s.tokenize(texts, stopwords="en", show_progress=False)
        retriever = bm25s.BM25()
        retriever.index(tokens, show_progress=False)
        return cls(retriever, ids)

    def query(self, text: str, k: int) -> list[tuple[str, float]]:
        k = min(k, len(self.ids))
        if k == 0:
            return []
        qt = bm25s.tokenize([text], stopwords="en", show_progress=False)
        results, scores = self.retriever.retrieve(qt, k=k, show_progress=False)
        return [(self.ids[int(i)], float(s))
                for i, s in zip(results[0], scores[0])]
