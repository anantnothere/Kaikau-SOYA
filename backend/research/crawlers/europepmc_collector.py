"""Europe PMC collector (free REST API, no key; includes MEDLINE, PMC and AGRICOLA records).

Uses the same domain/query map and record schema as the OpenAlex collector, so both feed
one registry (`research/source_registry/registry.jsonl`). The registry is saved after every
query, so an interrupted run loses nothing. Only metadata + abstracts are stored; abstracts of
non-open-access works are stripped from the distributable export by QC.

Run:  python -m research.crawlers.europepmc_collector [--pages 2]
"""
from __future__ import annotations

import argparse
import json
import time

import httpx

from app.core.paths import RESEARCH
from research.crawlers.openalex_collector import ECON_RE, QUERIES, SOY_RE, UA, norm_title

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
REG = RESEARCH / "source_registry" / "registry.jsonl"


def load_registry(path=None) -> dict[str, dict]:
    path = path or REG
    reg: dict[str, dict] = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln); reg[r["openalex_id"]] = r
    return reg


def save_registry(reg: dict[str, dict], path=None) -> None:
    path = path or REG
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in reg.values():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def to_record(w: dict, domain: str, query: str) -> dict | None:
    title = (w.get("title") or "").strip().rstrip(".")
    abstract = (w.get("abstractText") or "").replace("<h4>", " ").replace("</h4>", ": ")
    if not title or not abstract:
        return None
    text = f"{title} {abstract}"
    if domain in ("indian_mandi_market", "commodity_economics"):
        if not (SOY_RE.search(text) or ECON_RE.search(text)):
            return None
    elif not SOY_RE.search(text):
        return None
    types = [t.lower() for t in ((w.get("pubTypeList") or {}).get("pubType") or [])]
    if any("retract" in t or "erratum" in t or "comment" in t for t in types):
        return None
    ptype = "review" if any("review" in t for t in types) else ("preprint" if w.get("source") == "PPR" else "article")
    if any("meta-analysis" in t or "systematic review" in t for t in types):
        title_tag = True
    else:
        title_tag = False
    journal = (((w.get("journalInfo") or {}).get("journal") or {}).get("title"))
    doi = w.get("doi")
    pid = f"EPMC:{w.get('source')}:{w.get('id')}"
    url = f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/{w.get('source')}/{w.get('id')}"
    kws = ((w.get("keywordList") or {}).get("keyword") or [])[:5]
    authors = [a.strip() for a in (w.get("authorString") or "").rstrip(".").split(",") if a.strip()][:12]
    try:
        year = int(w.get("pubYear"))
    except (TypeError, ValueError):
        year = None
    return dict(
        openalex_id=pid, source_db="Europe PMC", doi=doi, title=title, authors=authors, year=year,
        venue=journal, venue_type="journal" if journal else None, publication_type=ptype,
        meta_analysis=title_tag, domain=domain, query=query, cited_by=w.get("citedByCount", 0),
        is_oa=w.get("isOpenAccess") == "Y", oa_status="oa" if w.get("isOpenAccess") == "Y" else "closed",
        license=w.get("license") or None, url=url, keywords=kws, abstract=abstract,
        language=w.get("language"),
    )


SOY_FIELD = '(TITLE:soy* OR TITLE:"glycine max" OR ABSTRACT:soybean* OR ABSTRACT:soy OR ABSTRACT:"glycine max")'


def fetch(client: httpx.Client, query: str, pages: int, page_size: int = 100, require_soy: bool = True) -> list[dict]:
    out, cursor = [], "*"
    # match the topic in title/abstract only (full-text matching drags in unrelated highly-cited papers)
    terms = " AND ".join(f'(TITLE:{w} OR ABSTRACT:{w})' for w in query.replace("-", " ").split() if len(w) > 2)
    q = f"{terms} AND HAS_ABSTRACT:y AND PUB_YEAR:[1970 TO 2026]" + (f" AND {SOY_FIELD}" if require_soy else "")
    for _ in range(pages):
        for attempt in range(4):
            try:
                r = client.get(API, params={"query": q, "format": "json", "resultType": "core",
                                            "pageSize": page_size, "cursorMark": cursor}, timeout=60)
                r.raise_for_status()
                js = r.json()
                break
            except (httpx.HTTPError, ValueError):
                time.sleep(2 * (attempt + 1))
        else:
            return out
        res = (js.get("resultList") or {}).get("result") or []
        out.extend(res)
        nxt = js.get("nextCursorMark")
        if not res or not nxt or nxt == cursor:
            break
        cursor = nxt
        time.sleep(0.2)
    return out


def collect(pages: int = 2, domains: list[str] | None = None, shard: str | None = None) -> dict:
    """Collect into the main registry, or (with `shard`) into registry_<shard>.jsonl so several
    processes can run in parallel on different domains; then run with --merge."""
    main = load_registry()
    done_queries = {r.get("query") for r in main.values()}
    out_path = REG.with_name(f"registry_{shard}.jsonl") if shard else REG
    reg = load_registry(out_path) if shard else main
    seen_t = {norm_title(r["title"]) for r in [*main.values(), *reg.values()]}
    seen_d = {r["doi"].lower() for r in [*main.values(), *reg.values()] if r.get("doi")}
    added = 0
    with httpx.Client(headers={"User-Agent": UA}) as client:
        for domain, qs in QUERIES.items():
            if domains and domain not in domains:
                continue
            for q in qs:
                if shard and q in done_queries:
                    continue
                n_new = 0
                econ = domain in ("indian_mandi_market", "commodity_economics")
                for w in fetch(client, q, pages, require_soy=not econ or "soy" in q.lower()):
                    rec = to_record(w, domain, q)
                    if not rec or rec["openalex_id"] in reg:
                        continue
                    nt = norm_title(rec["title"])
                    if nt in seen_t or (rec["doi"] and rec["doi"].lower() in seen_d):
                        continue
                    reg[rec["openalex_id"]] = rec; seen_t.add(nt)
                    if rec["doi"]:
                        seen_d.add(rec["doi"].lower())
                    added += 1; n_new += 1
                save_registry(reg, out_path)
                print(f"[{domain}] {q!r}: +{n_new}, registry={len(reg)}", flush=True)
    return dict(total=len(reg), added=added)


def merge_shards() -> dict:
    reg = load_registry()
    seen_t = {norm_title(r["title"]) for r in reg.values()}
    seen_d = {r["doi"].lower() for r in reg.values() if r.get("doi")}
    shards = sorted(REG.parent.glob("registry_*.jsonl"))
    for p in shards:
        for r in load_registry(p).values():
            nt = norm_title(r["title"])
            if r["openalex_id"] in reg or nt in seen_t or (r.get("doi") and r["doi"].lower() in seen_d):
                continue
            reg[r["openalex_id"]] = r; seen_t.add(nt)
            if r.get("doi"):
                seen_d.add(r["doi"].lower())
    save_registry(reg)
    for p in shards:
        p.unlink()
    return dict(total=len(reg), shards=len(shards))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--domains", nargs="*")
    ap.add_argument("--shard")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    print(merge_shards() if a.merge else collect(a.pages, a.domains, a.shard))

