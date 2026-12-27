"""Lightweight offline embedding provider using signed feature hashing.

Supports English/Latin and Hindi Devanagari (\\u0900-\\u097F) text with zero
heavy ML dependencies (Python stdlib only).
"""

from __future__ import annotations

import hashlib
import math
import re

# Matches Devanagari words (including combining marks / ZWJ / ZWNJ) and Latin/numeric tokens.
_TOKEN_RE = re.compile(
    r"[\u0900-\u097F]+(?:[\u0900-\u097F\u200C\u200D]*)|[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*"
)


def tokenize(text: str) -> list[str]:
    """Tokenize Unicode text covering Latin/ASCII and Devanagari scripts."""
    if not text:
        return []
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _hash_feature(feature: str) -> tuple[int, float]:
    """Return a deterministic (bucket_hash, sign) pair using Blake2b."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, byteorder="little", signed=False)
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return val, sign


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two float vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


class LocalHashEmbeddingProvider:
    """Deterministic L2-normalized signed feature-hashing embedder (Weinberger-style).

    Extracts unigrams and character 3-grams from Unicode-aware tokens
    (Latin + Devanagari) and projects them into a fixed-size dense vector.
    """

    def __init__(self, dim: int = 256, name: str = "local-hash-256") -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive")
        self.dim = dim
        self.name = name

    def _add_feature(self, vec: list[float], feature: str, weight: float) -> None:
        h, sign = _hash_feature(feature)
        vec[h % self.dim] += sign * weight

    def embed(self, text: str) -> list[float]:
        """Embed a single text string into an L2-normalized vector of length `dim`."""
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        if not tokens:
            return vec

        for tok in tokens:
            # Unigram feature (primary semantic signal)
            self._add_feature(vec, f"u:{tok}", 1.0)

            # Character 3-grams for morphological / subword / fuzzy matching
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    self._add_feature(vec, f"c3:{tok[i : i + 3]}", 0.5)
            else:
                self._add_feature(vec, f"c3:{tok}", 0.5)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            inv_norm = 1.0 / norm
            vec = [v * inv_norm for v in vec]
        return vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of text strings."""
        return [self.embed(t) for t in texts]


def embed_texts(texts: list[str], dim: int = 256) -> list[list[float]]:
    """Convenience helper to embed a list of texts with LocalHashEmbeddingProvider."""
    provider = LocalHashEmbeddingProvider(dim=dim, name=f"local-hash-{dim}")
    return provider.embed_texts(texts)
