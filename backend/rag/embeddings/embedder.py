"""Embedding backends.

Default: BAAI/bge-small-en-v1.5 (384-d, sentence-transformers, CPU friendly).
Fallback (no torch / offline): TF-IDF + TruncatedSVD (LSA) — always available, so the
system degrades gracefully instead of failing.
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

EMBED_MODEL = os.environ.get("KAIKAU_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    kind: str = "base"

    def encode_docs(self, texts: list[str]) -> np.ndarray: ...
    def encode_query(self, text: str) -> np.ndarray: ...
    def save(self, d: Path) -> None: ...


class STEmbedder(Embedder):
    kind = "sentence-transformers"

    def __init__(self, name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.name = name
        self.model = SentenceTransformer(name, device="cpu")

    def encode_docs(self, texts):
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype("float32")

    def encode_query(self, text):
        q = QUERY_PREFIX + text if "bge" in self.name.lower() else text
        return self.model.encode([q], normalize_embeddings=True)[0].astype("float32")

    def save(self, d: Path):
        (d / "embedder.txt").write_text(f"sentence-transformers\n{self.name}")


class LSAEmbedder(Embedder):
    kind = "tfidf-lsa"

    def __init__(self, dims: int = 256):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=120_000, stop_words="english")
        self.svd = TruncatedSVD(n_components=dims, random_state=0)
        self.fitted = False

    def encode_docs(self, texts):
        X = self.vec.fit_transform(texts)
        Z = self.svd.fit_transform(X)
        self.fitted = True
        return (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)).astype("float32")

    def encode_query(self, text):
        z = self.svd.transform(self.vec.transform([text]))[0]
        return (z / (np.linalg.norm(z) + 1e-9)).astype("float32")

    def save(self, d: Path):
        (d / "embedder.txt").write_text("tfidf-lsa")
        with open(d / "lsa.pkl", "wb") as fh:
            pickle.dump((self.vec, self.svd), fh)


def make_embedder(prefer: str = "auto") -> Embedder:
    if prefer in ("auto", "st"):
        try:
            return STEmbedder()
        except Exception as e:  # torch missing / model download blocked
            print(f"[embedder] sentence-transformers unavailable ({e}); using TF-IDF LSA fallback")
    return LSAEmbedder()


def load_embedder(d: Path) -> Embedder:
    kind = (d / "embedder.txt").read_text().splitlines()
    if kind[0] == "sentence-transformers":
        try:
            return STEmbedder(kind[1])
        except Exception as e:
            raise RuntimeError(f"Index was built with {kind[1]} but it cannot be loaded: {e}")
    e = LSAEmbedder()
    with open(d / "lsa.pkl", "rb") as fh:
        e.vec, e.svd = pickle.load(fh)
    e.fitted = True
    return e
