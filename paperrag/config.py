"""RunConfig + a tiny name registry.

A RunConfig fully describes one pipeline build (chunking, augmentation,
embedding, fusion). It hashes to a stable short id used to namespace artifacts
under runs/<hash>/, so many configs coexist and stage caching can key off it.

The registry lets stages expose named, swappable strategies — experiments are
then config edits (`chunker: "by_section"`) rather than code changes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


# --- name registry -----------------------------------------------------------
# Each stage creates a Registry; strategies register via @reg.register("name").

class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._fns: dict[str, Callable] = {}

    def register(self, name: str) -> Callable:
        def deco(fn: Callable) -> Callable:
            if name in self._fns:
                raise ValueError(f"{self.kind} strategy {name!r} already registered")
            self._fns[name] = fn
            return fn
        return deco

    def get(self, name: str) -> Callable:
        if name not in self._fns:
            raise KeyError(
                f"unknown {self.kind} {name!r}; have {sorted(self._fns)}")
        return self._fns[name]

    def names(self) -> list[str]:
        return sorted(self._fns)


# --- run configuration -------------------------------------------------------

@dataclass(frozen=True)
class RunConfig:
    """One reproducible build. Edit fields to run an experiment."""

    name: str = "baseline"

    # stage 2: chunking
    chunker: str = "by_section"
    chunk_params: dict[str, Any] = field(default_factory=dict)

    # stage 3: augmentation (ordered list of transforms applied to each chunk)
    augmenters: tuple[str, ...] = ("prepend_section_path",)

    # stage 4: embedding (dense index)
    embedder: str = "openai"
    embed_model: str = "text-embedding-3-small"

    # stage 5: retrieval + reciprocal rank fusion
    bm25_top_k: int = 50
    vector_top_k: int = 50
    rrf_k: int = 60
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
    final_top_k: int = 10

    def fingerprint(self) -> dict[str, Any]:
        """The fields that affect built artifacts (excludes display name)."""
        d = asdict(self)
        d.pop("name")
        return d

    def hash(self) -> str:
        blob = json.dumps(self.fingerprint(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    # Sub-hashes let stages cache independently: changing rrf_k must not
    # invalidate chunks or embeddings.
    def _sub(self, keys: list[str]) -> str:
        d = {k: getattr(self, k) for k in keys}
        blob = json.dumps(d, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def chunk_hash(self) -> str:
        return self._sub(["chunker", "chunk_params", "augmenters"])

    def embed_hash(self) -> str:
        # embeddings depend on the chunk text (chunk_hash) + the model
        return hashlib.sha256(
            (self.chunk_hash() + self.embedder + self.embed_model).encode()
        ).hexdigest()[:12]
