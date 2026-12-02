"""Hybrid retrieval engine: dense (FAISS inner product on normalised embeddings) +
sparse (BM25) → reciprocal-rank fusion → cross-encoder rerank → source-quality prior.

Vector store choice: FAISS flat index on disk. At the expected scale (≤ ~100k chunks) a
flat index is exact, fast on CPU and needs no server; Qdrant can replace it by
implementing the same `search_dense` method (see docs/ARCHITECTURE.md).

Build:  python -m rag.retrieval.engine --build      (from backend/)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import time
from pathlib import Path

import numpy as np

from app.core.paths import DIST_INDEX_DIR, INDEX_DIR, active_index_dir
from rag.chunking.chunker import Chunk, chunk_doc
from rag.citations.citations import format_citation
from rag.embeddings.embedder import load_embedder, make_embedder
from rag.ingestion.loaders import TIER, load_all

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)?")
STOP = set("the a an of and or in on for to with by from at is are was were be as that this these those it its into than via using use used".split())


def tokenize(t: str) -> list[str]:
    return [w for w in TOKEN_RE.findall(t.lower()) if w not in STOP and len(w) > 1]


def build_index(out: Path = INDEX_DIR, include_reports: bool = True, prefer: str = "auto",
                redistributable_only: bool = False) -> dict:
    from rank_bm25 import BM25Okapi
    import faiss
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    docs = load_all(include_reports=include_reports)
    if redistributable_only:
        docs = [d for d in docs if d.redistributable]
    chunks: list[Chunk] = [c for d in docs for c in chunk_doc(d)]
    texts = [c.text for c in chunks]
    emb = make_embedder(prefer)
    X = emb.encode_docs(texts)
    index = faiss.IndexFlatIP(X.shape[1]); index.add(X)
    faiss.write_index(index, str(out / "dense.faiss"))
    emb.save(out)
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    with open(out / "bm25.pkl", "wb") as fh:
        pickle.dump(bm25, fh)
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    stats = {"n_docs": len(docs), "n_chunks": len(chunks), "embedder": emb.kind, "dim": int(X.shape[1]),
             "by_collection": {}, "seconds": round(time.time() - t0, 1)}
    for c in chunks:
        stats["by_collection"][c.collection] = stats["by_collection"].get(c.collection, 0) + 1
    (out / "index_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def derive_dist_index(out: Path, src: Path = INDEX_DIR) -> dict:
    """Redistributable-only index derived from an existing local index without re-encoding:
    keeps chunks flagged redistributable (no licensed report text, no closed-access abstracts)."""
    from rank_bm25 import BM25Okapi
    import faiss
    t0 = time.time()
    rows = [json.loads(l) for l in (src / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    index = faiss.read_index(str(src / "dense.faiss"))
    keep = [i for i, r in enumerate(rows) if r.get("redistributable")]
    X = np.vstack([index.reconstruct(i) for i in keep]).astype("float32")
    out.mkdir(parents=True, exist_ok=True)
    sub = faiss.IndexFlatIP(X.shape[1]); sub.add(X)
    faiss.write_index(sub, str(out / "dense.faiss"))
    for f in ("embedder.txt", "lsa.pkl"):
        if (src / f).exists():
            (out / f).write_bytes((src / f).read_bytes())
    kept = [rows[i] for i in keep]
    with open(out / "bm25.pkl", "wb") as fh:
        pickle.dump(BM25Okapi([tokenize(r["text"]) for r in kept]), fh)
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    src_stats = json.loads((src / "index_stats.json").read_text())
    stats = {"n_docs": len({r["doc_id"] for r in kept}), "n_chunks": len(kept), "embedder": src_stats["embedder"],
             "dim": int(X.shape[1]), "by_collection": {}, "derived_from_local_index": True,
             "excluded_chunks": len(rows) - len(kept), "seconds": round(time.time() - t0, 1)}
    for r in kept:
        stats["by_collection"][r["collection"]] = stats["by_collection"].get(r["collection"], 0) + 1
    (out / "index_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


class Retriever:
    def __init__(self, d: Path | None = None, use_reranker: bool = True):
        d = d or active_index_dir()
        if not (d / "chunks.jsonl").exists():
            raise FileNotFoundError(f"RAG index not built at {d}. Run: python -m rag.retrieval.engine --build")
        self.index = self.emb = None
        lite = os.environ.get("KAIKAU_RAG_LITE") == "1"   # low-memory hosting: BM25 only, no torch
        if lite:
            use_reranker = False
        if (d / "dense.faiss").exists() and not lite:
            import faiss
            self.index = faiss.read_index(str(d / "dense.faiss"))
            self.emb = load_embedder(d)
        with open(d / "bm25.pkl", "rb") as fh:
            self.bm25 = pickle.load(fh)
        self.chunks = [json.loads(l) for l in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.stats = json.loads((d / "index_stats.json").read_text())
        self.reranker = None
        if use_reranker:
            from rag.reranking.reranker import Reranker
            self.reranker = Reranker()

    def search(self, query: str, k: int = 8, collections: list[str] | None = None, candidates: int = 60,
               min_year: int | None = None) -> list[dict]:
        dense = []
        if self.index is not None:
            qv = self.emb.encode_query(query)
            D, I = self.index.search(qv[None, :], min(len(self.chunks), candidates * 4))
            dense = [(int(i), float(s)) for i, s in zip(I[0], D[0]) if i >= 0]
        bm = self.bm25.get_scores(tokenize(query))
        sparse_idx = np.argsort(-bm)[: candidates * 4]
        allowed = (lambda i: (not collections or self.chunks[i]["collection"] in collections)
                   and (not min_year or (self.chunks[i].get("year") or 9999) >= min_year))
        dense = [(i, s) for i, s in dense if allowed(i)][:candidates]
        sparse = [(int(i), float(bm[i])) for i in sparse_idx if bm[i] > 0 and allowed(int(i))][:candidates]
        # reciprocal-rank fusion
        fused: dict[int, float] = {}
        for rank, (i, _) in enumerate(dense):
            fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        for rank, (i, _) in enumerate(sparse):
            fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        cand = sorted(fused, key=lambda i: -fused[i])[:candidates]
        dsc = dict(dense); ssc = dict(sparse)
        if self.reranker and self.reranker.available:
            rr = self.reranker.scores(query, [self.chunks[i]["text"][:1500] for i in cand])
        else:
            rr = [0.0] * len(cand)
        results = []
        for i, r in zip(cand, rr):
            c = self.chunks[i]
            tier = TIER.get(c["source_type"], 3)
            prior = {1: 0.6, 2: 0.4, 3: 0.2, 4: 0.0, 5: -0.3}.get(tier, 0)
            if c["citation"].get("kind") == "paper":
                prior += min(0.4, math.log1p(c["citation"].get("cited_by") or 0) / 20)
            score = (r if self.reranker and self.reranker.available else fused[i] * 60) + prior
            results.append(dict(chunk_id=c["chunk_id"], doc_id=c["doc_id"], text=c["text"], collection=c["collection"],
                                title=c["title"], section=c["section"], year=c.get("year"), source_type=c["source_type"],
                                quality_tier=tier, score=round(score, 4), dense=round(dsc.get(i, 0), 4),
                                bm25=round(ssc.get(i, 0), 3), rerank=round(r, 4),
                                citation=format_citation(c["citation"])))
        results.sort(key=lambda x: -x["score"])
        # diversity: at most 2 chunks per document
        out, per_doc = [], {}
        for r in results:
            if per_doc.get(r["doc_id"], 0) >= 2:
                continue
            per_doc[r["doc_id"]] = per_doc.get(r["doc_id"], 0) + 1
            out.append(r)
            if len(out) >= k:
                break
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--no-reports", action="store_true", help="exclude licensed report text")
    ap.add_argument("--lsa", action="store_true", help="force TF-IDF LSA embeddings")
    ap.add_argument("--dist", type=Path, help="build a redistributable-only index into this directory "
                    "(no licensed report text, no closed-access abstracts) — used for packaging")
    ap.add_argument("--lite", type=Path, help="write a BM25-only copy of models/rag_index_dist here")
    ap.add_argument("--query")
    a = ap.parse_args()
    if a.build:
        print(json.dumps(build_index(include_reports=not a.no_reports, prefer="lsa" if a.lsa else "auto"), indent=2))
    if a.lite:   # BM25-only copy of the redistributable index for low-memory hosting (e.g. Render free)
        src = DIST_INDEX_DIR
        a.lite.mkdir(parents=True, exist_ok=True)
        for f in ("chunks.jsonl", "bm25.pkl"):
            (a.lite / f).write_bytes((src / f).read_bytes())
        st = json.loads((src / "index_stats.json").read_text())
        st.update(embedder="bm25-only (lite)", dim=0, lite_of="rag_index_dist")
        (a.lite / "index_stats.json").write_text(json.dumps(st, indent=2))
        print(st)
    if a.dist:
        if (INDEX_DIR / "chunks.jsonl").exists() and (INDEX_DIR / "dense.faiss").exists():
            print(json.dumps(derive_dist_index(a.dist), indent=2))
        else:
            print(json.dumps(build_index(a.dist, include_reports=False, prefer="lsa" if a.lsa else "auto",
                                         redistributable_only=True), indent=2))
    if a.query:
        for r in Retriever().search(a.query, k=5):
            print(round(r["score"], 3), r["collection"], "|", r["title"][:90], "|", r["citation"]["label"][:100])
