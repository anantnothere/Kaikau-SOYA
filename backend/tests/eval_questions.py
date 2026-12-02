"""Evaluate routing and retrieval on the 120-question set → reports/rag_evaluation.md.

Run (from backend/):  python -m tests.eval_questions
Metrics: routing accuracy (expected intent detected), retrieval hit@5 (≥1 of the top-5 chunks from a
relevant collection), MRR@10 on collection relevance, and source-type mix of the top-5.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from app.agents import router
from app.core.paths import REPORTS
from tests.question_set import Q


def evaluate(retriever=None) -> dict:
    rows = []
    for q, intent, cols in Q:
        detected = router.detect_intents(q)
        row = dict(q=q, intent=intent, routed=intent in detected, detected=detected)
        if retriever is not None:
            hits = retriever.search(q, k=10)
            rel = [h["collection"] in cols for h in hits]
            row["hit5"] = any(rel[:5])
            row["rr"] = next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0)
            row["top_types"] = [h["citation"].get("type", "") for h in hits[:5]]
            row["top1"] = f"{hits[0]['collection']}: {hits[0]['title'][:70]}" if hits else ""
        rows.append(row)
    n = len(rows)
    out = dict(n=n, routing_accuracy=sum(r["routed"] for r in rows) / n, rows=rows)
    if retriever is not None:
        out["hit_at_5"] = sum(r["hit5"] for r in rows) / n
        out["mrr_at_10"] = sum(r["rr"] for r in rows) / n
        out["type_mix_top5"] = Counter(t for r in rows for t in r["top_types"]).most_common()
    return out


def main() -> None:
    from rag.retrieval.engine import Retriever
    res = evaluate(Retriever())
    by_intent = defaultdict(list)
    for r in res["rows"]:
        by_intent[r["intent"]].append(r)
    md = ["# Kaikau SOYA — question-set evaluation", "",
          f"{res['n']} questions across biology, biochemistry, proteins, nutrition, flavour, processing, food innovation, markets, cost and citations.", "",
          "| Metric | Value |", "|---|---|",
          f"| Routing accuracy (expected tool intent detected) | {res['routing_accuracy']:.1%} |",
          f"| Retrieval hit@5 (relevant collection in top 5) | {res['hit_at_5']:.1%} |",
          f"| Retrieval MRR@10 | {res['mrr_at_10']:.3f} |", "",
          "## By intent", "", "| Intent | n | Routing | Hit@5 |", "|---|---|---|---|"]
    for k, rs in sorted(by_intent.items()):
        md.append(f"| {k} | {len(rs)} | {sum(r['routed'] for r in rs)/len(rs):.0%} | {sum(r['hit5'] for r in rs)/len(rs):.0%} |")
    md += ["", "## Source types in top-5 results", "", "| Type | Count |", "|---|---|"]
    md += [f"| {t} | {c} |" for t, c in res["type_mix_top5"]]
    miss = [r for r in res["rows"] if not r["routed"] or not r["hit5"]]
    md += ["", f"## Misses ({len(miss)})", "", "| Question | Expected intent | Detected | Hit@5 | Top-1 |", "|---|---|---|---|---|"]
    md += [f"| {r['q']} | {r['intent']} | {', '.join(r['detected'])} | {'✓' if r['hit5'] else '✗'} | {r['top1']} |" for r in miss]
    md += ["", "Note: retrieval relevance is judged at the collection level (automatic). Answer-level faithfulness with an LLM "
           "requires an API key and is not included in this offline run."]
    (REPORTS / "rag_evaluation.md").write_text("\n".join(md), encoding="utf-8")
    (REPORTS / "rag_evaluation.json").write_text(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "type_mix_top5")}, indent=1))


if __name__ == "__main__":
    main()
