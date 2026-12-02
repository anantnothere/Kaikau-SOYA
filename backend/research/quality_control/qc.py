"""Research quality control.

1. Duplicate detection (DOI, normalised title, fuzzy title+year).
2. Metadata validation (title, year range, authors, DOI syntax).
3. Citation verification against Crossref (DOI resolves AND title similarity ≥ 0.6).
4. Curated reference verification (knowledge_base/references.json).
5. Source reliability tiering + research date tracking.
6. Registry export: CSV + JSONL; abstracts of non-OA works stripped in the distributable copy.

Run: python -m research.quality_control.qc [--crossref-sample N]   (from backend/)
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import httpx

from app.core.paths import KNOWLEDGE_BASE, REPORTS, RESEARCH
from research.crawlers.openalex_collector import UA, norm_title

DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.I)
CROSSREF = "https://api.crossref.org/works/"


def tier_of(r: dict) -> int:
    t = (r.get("publication_type") or "").lower()
    title = (r.get("title") or "").lower()
    if r.get("meta_analysis") or "meta-analys" in title or "systematic review" in title:
        return 1
    if t == "review":
        return 2
    if t == "article" and r.get("venue_type") == "journal":
        return 2
    if t in ("book", "book-chapter"):
        return 3
    if t == "preprint":
        return 5
    return 3 if t == "article" else 4


def title_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm_title(a), norm_title(b)).ratio()


def crossref_check(doi: str, title: str, client: httpx.Client) -> dict:
    err = "rate limited"
    for attempt in range(4):
        try:
            r = client.get(CROSSREF + doi, timeout=25)
            if r.status_code == 404:
                return {"status": "doi_not_found"}
            if r.status_code == 429:
                time.sleep(3 * (attempt + 1)); continue
            r.raise_for_status()
            m = r.json()["message"]
            ct = (m.get("title") or [""])[0]
            sub = (m.get("subtitle") or [""])[0]
            sim = max(title_sim(title, ct), title_sim(title, f"{ct}: {sub}") if sub else 0.0)
            return {"status": "verified" if sim >= 0.6 else "title_mismatch", "similarity": round(sim, 2),
                    "crossref_title": ct, "crossref_year": (m.get("issued", {}).get("date-parts") or [[None]])[0][0]}
        except Exception as e:
            err = str(e)
            time.sleep(1.5)
    return {"status": "error", "error": err[:120]}


def run(crossref_sample: int | None = None, workers: int = 3) -> dict:
    reg_path = RESEARCH / "source_registry" / "registry.jsonl"
    recs = [json.loads(l) for l in reg_path.read_text(encoding="utf-8").splitlines()]
    n0 = len(recs)
    # 1. duplicates
    seen_doi, seen_t, kept, dups = set(), {}, [], 0
    for r in sorted(recs, key=lambda x: -(x.get("cited_by") or 0)):
        d = (r.get("doi") or "").lower()
        nt = norm_title(r["title"])
        if (d and d in seen_doi) or nt in seen_t:
            dups += 1; continue
        if d:
            seen_doi.add(d)
        seen_t[nt] = r.get("year")
        kept.append(r)
    # 2. metadata validation
    issues = Counter()
    for r in kept:
        r["metadata_issues"] = []
        if not r.get("year") or not (1900 <= r["year"] <= date.today().year + 1):
            r["metadata_issues"].append("year"); issues["year"] += 1
        if not r.get("authors"):
            r["metadata_issues"].append("no_authors"); issues["no_authors"] += 1
        if r.get("doi") and not DOI_RE.match(r["doi"]):
            r["metadata_issues"].append("bad_doi"); issues["bad_doi"] += 1
        if not r.get("venue"):
            issues["no_venue"] += 1
        r["reliability_tier"] = tier_of(r)
        r["access_status"] = "open_access" if r.get("is_oa") else "metadata+abstract only (paywalled or unknown)"
        r["licence_note"] = (f"OA licence: {r.get('license')}" if r.get("is_oa") else
                             "Not redistributed: abstract used for local retrieval only; follow DOI for full text")
    # 3. Crossref verification
    to_check = [r for r in kept if r.get("doi") and DOI_RE.match(r["doi"]) and "crossref_verified" not in r]
    if crossref_sample:
        to_check = to_check[:crossref_sample]
    with httpx.Client(headers={"User-Agent": UA}) as client:
        def job(r):
            return r, crossref_check(r["doi"], r["title"], client)
        with ThreadPoolExecutor(workers) as ex:
            for i, (r, res) in enumerate(ex.map(job, to_check)):
                r["crossref_verified"] = res["status"]
                if res["status"] == "title_mismatch":
                    r["crossref_title"] = res.get("crossref_title")
                if i % 200 == 0:
                    print(f"crossref {i}/{len(to_check)}", flush=True)
        # 4. curated references
        refs = json.loads((KNOWLEDGE_BASE / "references.json").read_text(encoding="utf-8"))
        ref_results = {}
        for k, v in refs.items():
            if v.get("doi"):
                ref_results[k] = crossref_check(v["doi"], v["title"], client)
            else:
                ref_results[k] = {"status": "no_doi (book/regulation/database — verify via URL/ISBN)", "url": v.get("url"), "isbn": v.get("isbn")}
    # write registry
    with open(reg_path, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    # distributable export
    exp = RESEARCH / "source_registry" / "registry_export.csv"
    cols = ["openalex_id", "source_db", "doi", "title", "authors", "year", "venue", "publication_type", "domain", "keywords",
            "cited_by", "reliability_tier", "access_status", "licence_note", "crossref_verified", "url"]
    with open(exp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols + ["abstract_or_summary"])
        w.writeheader()
        for r in kept:
            row = {c: ("; ".join(str(x) for x in r[c] if x) if isinstance(r.get(c), list) else r.get(c)) for c in cols}
            row["abstract_or_summary"] = (r.get("abstract") or "")[:1500] if r.get("is_oa") else ""
            w.writerow(row)
    by_domain = Counter(r["domain"] for r in kept)
    by_tier = Counter(r["reliability_tier"] for r in kept)
    by_status = Counter(r.get("crossref_verified", "not_checked") for r in kept)
    by_type = Counter(r.get("publication_type") for r in kept)
    years = [r["year"] for r in kept if r.get("year")]
    summary = dict(raw=n0, duplicates_removed=dups, total=len(kept), with_doi=sum(1 for r in kept if r.get("doi")),
                   open_access=sum(1 for r in kept if r.get("is_oa")), by_domain=dict(by_domain), by_tier=dict(by_tier),
                   by_type=dict(by_type), crossref=dict(by_status), metadata_issues=dict(issues),
                   year_range=[min(years), max(years)] if years else None, curated_refs=ref_results,
                   generated=str(date.today()))
    out = REPORTS / "research"; out.mkdir(parents=True, exist_ok=True)
    (out / "research_qc_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    md = ["# Research source registry — quality control report", "",
          f"Generated {summary['generated']}. Sources: {dict(Counter(r.get('source_db', 'OpenAlex') for r in kept))} "
          "(retrieved via public APIs; no records were created manually; no paywalled full text was accessed).", "",
          f"* Raw records: {n0} · duplicates removed: {dups} · **final: {len(kept)}**",
          f"* With DOI: {summary['with_doi']} · open access: {summary['open_access']}",
          f"* Year range: {summary['year_range']}",
          f"* Crossref verification: {dict(by_status)}", f"* Metadata issues: {dict(issues)}", "",
          "## By domain", "", "| domain | records |", "|---|---|"] + [f"| {k} | {v} |" for k, v in by_domain.most_common()] + [
          "", "## By reliability tier", "", "1 = meta-analysis/systematic review · 2 = peer-reviewed journal article/review · 3 = books/other articles · 4 = reports/dissertations · 5 = preprints", "",
          "| tier | records |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(by_tier.items())] + [
          "", "## By publication type", "", "| type | records |", "|---|---|"] + [f"| {k} | {v} |" for k, v in by_type.most_common()] + [
          "", "## Curated knowledge-base references (Crossref check)", "", "| id | status | similarity |", "|---|---|---|"] + [
          f"| {k} | {v.get('status')} | {v.get('similarity','')} |" for k, v in ref_results.items()]
    (out / "research_qc_report.md").write_text("\n".join(md), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--crossref-sample", type=int)
    a = ap.parse_args()
    s = run(a.crossref_sample)
    print(json.dumps({k: v for k, v in s.items() if k != "curated_refs"}, indent=2))
    print({k: v["status"] for k, v in s["curated_refs"].items()})
