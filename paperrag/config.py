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
from dataclasses import asdict, dataclass, field, fields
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

    # stage 2: block filters (run on the doc model BEFORE chunking) + chunking
    block_filters: tuple[str, ...] = ("drop_frontmatter",)
    chunker: str = "by_section"
    chunk_params: dict[str, Any] = field(default_factory=dict)

    # stage 3: augmentation (ordered text transforms applied to each chunk)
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
        return self._sub(["block_filters", "chunker", "chunk_params", "augmenters"])

    # Note: the embedding cache is content-addressed (keyed by the actual chunk
    # texts), not by a config-derived hash — see embed.content_key. That way a
    # code change that alters chunk text invalidates embeddings automatically.

    # --- construction from files / dicts -------------------------------------

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunConfig":
        d = dict(d)
        for k in ("block_filters", "augmenters"):
            if k in d and d[k] is not None:
                d[k] = tuple(d[k])
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}; "
                             f"valid keys: {sorted(known)}")
        return cls(**d)


# --- file loading + CLI overrides --------------------------------------------

import os
from pathlib import Path

import yaml

CONFIG_DIR = Path("config/experiments")


def load_config(name_or_path: str) -> RunConfig:
    """Resolve a config by file path or by name (config/experiments/<name>.yaml)."""
    p = Path(name_or_path)
    if not p.exists() and p.suffix == "":
        p = CONFIG_DIR / f"{name_or_path}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"no config at {name_or_path!r} (looked at {p})")
    return RunConfig.from_dict(yaml.safe_load(p.read_text(encoding="utf-8")) or {})


def _coerce(value: str) -> Any:
    """Parse a --set value as YAML scalar (int/float/bool/str/list)."""
    return yaml.safe_load(value)


def apply_overrides(config: RunConfig, sets: list[str]) -> RunConfig:
    """Apply `key=value` / `chunk_params.key=value` overrides, returning a new config."""
    d = asdict(config)
    for item in sets:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        val = _coerce(raw)
        if "." in key:
            head, sub = key.split(".", 1)
            if head not in d or not isinstance(d[head], dict):
                raise ValueError(f"--set {key}: {head!r} is not a dict field")
            d[head][sub] = val
        else:
            if key not in d:
                raise ValueError(f"--set: unknown field {key!r}")
            d[key] = val
    return RunConfig.from_dict(d)
