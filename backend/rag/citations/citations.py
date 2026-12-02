"""Citation formatting. Citations are built ONLY from stored metadata of retrieved
chunks — the LLM is instructed to cite by [n] index and never to invent references."""
from __future__ import annotations


def format_citation(c: dict) -> dict:
    kind = c.get("kind")
    if kind == "paper":
        label = f"{c.get('authors','')} ({c.get('year','n.d.')}). {c.get('title','')}. {c.get('venue') or ''}".strip()
        link = f"https://doi.org/{c['doi']}" if c.get("doi") else c.get("url")
        return {"label": label, "url": link, "type": f"peer-reviewed / scholarly ({c.get('source_db') or 'OpenAlex'})", "year": c.get("year"),
                "doi": c.get("doi"), "verified": c.get("verified")}
    if kind == "kb":
        refs = [r for r in (c.get("refs") or {}).values() if r]
        sub = "; ".join(f"{r['authors']} ({r['year']}) {r['title']}" + (f" doi:{r['doi']}" if r.get('doi') else "") for r in refs[:4])
        return {"label": f"Kaikau SOYA curated synthesis ({c.get('file')}) — based on: {sub}", "url": None,
                "type": "curated synthesis", "evidence": c.get("evidence"),
                "underlying": [{"title": r["title"], "year": r["year"], "doi": r.get("doi"), "url": r.get("url")} for r in refs]}
    if kind == "report":
        return {"label": f"Agriwatch, Oil Seed & Oil Meal Monthly ({c.get('report_month')}), p.{c.get('page')} — user-supplied licensed report",
                "url": None, "type": "commercial market research", "year": int(str(c.get("report_month"))[:4])}
    if kind == "model_report":
        return {"label": f"Kaikau SOYA model documentation: {c.get('file')}", "url": None, "type": "internal model report"}
    return {"label": c.get("file", "user document"), "url": None, "type": kind or "document"}
