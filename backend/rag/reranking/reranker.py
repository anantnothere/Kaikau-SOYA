"""Cross-encoder reranking (ms-marco-MiniLM-L-6-v2). Optional: if it cannot load, the
retriever keeps the fused hybrid ranking."""
from __future__ import annotations

import os

RERANK_MODEL = os.environ.get("KAIKAU_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")


class Reranker:
    def __init__(self):
        self.model = None
        if os.environ.get("KAIKAU_DISABLE_RERANK") == "1":
            return
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(RERANK_MODEL, device="cpu", max_length=384)
        except Exception as e:
            print(f"[reranker] disabled ({e})")

    @property
    def available(self) -> bool:
        return self.model is not None

    def scores(self, query: str, passages: list[str]) -> list[float]:
        if not self.model or not passages:
            return [0.0] * len(passages)
        return [float(s) for s in self.model.predict([(query, p) for p in passages], batch_size=32)]
