"""Phase 4: collect REAL soybean literature metadata from the OpenAlex public API.

* No scraping, no paywall bypass: only the OpenAlex REST API (CC0 metadata).
* Every record keeps the OpenAlex ID + DOI so it can be re-verified.
* Abstracts are reconstructed from OpenAlex's inverted index; they are used locally for
  retrieval. The distributable registry strips abstracts of non-open-access works
  (see `research_pipeline/export_registry.py`).
* Idempotent & incremental: re-running merges new works into the existing registry.

Run: python -m research.crawlers.openalex_collector   (from backend/)
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import httpx

from app.core.paths import RESEARCH

API = "https://api.openalex.org/works"
UA = "KaikauSoya-research-pipeline/1.0"
SELECT = ("id,doi,title,publication_year,type,authorships,primary_location,open_access,"
          "abstract_inverted_index,cited_by_count,topics,language,best_oa_location")

# domain -> list of search queries
QUERIES: dict[str, list[str]] = {
    "biology": [
        "Glycine max plant development growth stages", "soybean domestication Glycine soja", "soybean flowering photoperiod",
        "soybean seed development", "soybean root nodule Bradyrhizobium nitrogen fixation", "soybean drought stress tolerance",
        "soybean heat stress", "soybean salinity tolerance", "soybean photosynthesis yield", "soybean pod set abortion",
        "soybean yield determinants", "soybean diseases rust", "soybean yellow mosaic virus", "soybean insect pests",
        "soybean cyst nematode", "charcoal rot soybean Macrophomina", "soybean waterlogging", "soybean seed quality germination storage",
    ],
    "genetics": [
        "soybean genome sequence", "soybean QTL seed protein oil", "soybean breeding genomic selection",
        "soybean genetic diversity germplasm", "soybean gene expression transcriptome", "soybean CRISPR gene editing",
        "soybean maturity genes E1", "soybean pan-genome", "soybean marker assisted selection India",
    ],
    "biochemistry": [
        "soybean seed composition protein oil carbohydrate", "soybean isoflavones genistein daidzein", "soybean saponins",
        "soybean phytic acid", "raffinose stachyose soybean oligosaccharides", "soybean trypsin inhibitor Kunitz Bowman-Birk",
        "soybean lectin", "soybean lipoxygenase", "soybean oil fatty acid composition", "soy lecithin phospholipids",
        "soybean tocopherols phytosterols", "soybean phenolic antioxidant", "Maillard reaction soy protein",
        "soybean urease activity", "lipid oxidation soybean oil",
    ],
    "proteins": [
        "glycinin 11S globulin structure", "beta-conglycinin 7S globulin", "soy protein isolate functional properties",
        "soy protein gelation", "soy protein emulsifying properties", "soy protein solubility pH", "soy protein hydrolysate enzymatic hydrolysis",
        "soybean peptides bioactive", "soy protein denaturation aggregation heat", "soy protein extraction alkaline isoelectric precipitation",
        "soy protein concentrate production", "textured soy protein extrusion", "soy protein digestibility DIAAS PDCAAS",
        "soy protein amino acid composition", "soy protein foaming properties", "soy protein polysaccharide interaction",
    ],
    "nutrition": [
        "soy protein quality human nutrition", "soybean germination nutritional changes", "fermented soybean nutritional value",
        "soy isoflavones health meta-analysis", "soy protein cholesterol meta-analysis", "soybean antinutritional factors processing",
        "soaking cooking soybean nutrients", "soy foods iron zinc bioavailability", "soybean vitamins folate vitamin K",
        "soy protein muscle protein synthesis", "soy foods India malnutrition",
    ],
    "flavour_science": [
        "beany flavor soybean", "hexanal soymilk off-flavor", "soybean volatile compounds", "lipoxygenase null soybean flavor",
        "soy protein off-flavor binding", "bitterness soy peptides", "soymilk flavor blanching", "roasted soybean flavor",
        "astringency soy protein",
    ],
    "food_processing": [
        "soybean dehulling", "soybean oil solvent extraction hexane", "soybean mechanical pressing expeller", "aqueous enzymatic extraction soybean",
        "soymilk processing", "tofu coagulation", "high moisture extrusion soy protein meat analogue", "low moisture extrusion soy",
        "spray drying soy protein", "soybean storage moisture", "ultrasound soy protein modification", "high pressure processing soy",
        "soybean roasting", "soy protein membrane ultrafiltration", "okara utilization",
    ],
    "fermentation": [
        "tempeh fermentation Rhizopus", "natto Bacillus subtilis", "soy sauce fermentation", "fermented soybean paste doenjang miso",
        "soy yogurt fermentation lactic acid bacteria", "fermented soybean meal", "kinema fermented soybean",
    ],
    "food_innovation": [
        "soy meat analogue plant-based", "soy protein bar formulation", "soy fortified biscuits", "soy flour bread bakery",
        "soy snack extruded", "soy beverage formulation", "soy nuggets", "high protein snack plant protein", "soy chunks India",
        "hybrid meat soy protein", "soy dessert", "consumer acceptance soy foods",
    ],
    "indian_mandi_market": [
        "soybean price India market", "oilseed market India", "agricultural market APMC India price", "minimum support price oilseeds India",
        "soybean Madhya Pradesh production", "eNAM agricultural markets", "soybean marketing India farmers", "soybean meal export India",
        "edible oil import India", "agricultural price forecasting India ARIMA",
    ],
    "commodity_economics": [
        "soybean futures price volatility", "soybean price forecasting", "commodity price forecasting machine learning",
        "price transmission soybean international", "soybean crush margin", "vegetable oil prices palm oil soybean oil",
        "agricultural commodity price LSTM", "soybean trade China Brazil United States",
    ],
    "food_safety": [
        "soybean allergen Gly m", "aflatoxin soybean", "soy food safety microbial", "acrylamide soy", "pesticide residues soybean",
    ],
}

SOY_RE = re.compile(r"\bsoy|glycine max|glycinin|conglycinin|tofu|tempeh|natto|okara|soymilk|soya", re.I)
ECON_RE = re.compile(r"oilseed|commodit|agricultur|futures|price|edible oil|vegetable oil|mandi|APMC|MSP", re.I)
ALLOWED_TYPES = {"article", "review", "book", "book-chapter", "report", "dissertation", "preprint"}


def reconstruct_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = []
    for w, idxs in inv.items():
        pos.extend((i, w) for i in idxs)
    return " ".join(w for _, w in sorted(pos))


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())[:120]


def to_record(w: dict, domain: str, query: str) -> dict | None:
    title = (w.get("title") or "").strip()
    if not title or w.get("type") not in ALLOWED_TYPES:
        return None
    abstract = reconstruct_abstract(w.get("abstract_inverted_index"))
    text = f"{title} {abstract}"
    if domain in ("indian_mandi_market", "commodity_economics"):
        if not (SOY_RE.search(text) or ECON_RE.search(text)):
            return None
    elif not SOY_RE.search(text):
        return None
    loc = w.get("primary_location") or {}
    src = (loc.get("source") or {})
    oa = w.get("open_access") or {}
    authors = [a.get("author", {}).get("display_name") for a in (w.get("authorships") or [])][:12]
    return dict(
        openalex_id=w["id"], doi=(w.get("doi") or "").replace("https://doi.org/", "") or None,
        title=title, authors=[a for a in authors if a], year=w.get("publication_year"),
        venue=src.get("display_name"), venue_type=src.get("type"), publication_type=w.get("type"),
        domain=domain, query=query, cited_by=w.get("cited_by_count", 0),
        is_oa=bool(oa.get("is_oa")), oa_status=oa.get("oa_status"),
        license=(w.get("best_oa_location") or {}).get("license"),
        url=(loc.get("landing_page_url") or w.get("doi") or w["id"]),
        keywords=[t.get("display_name") for t in (w.get("topics") or [])][:5],
        abstract=abstract, language=w.get("language"),
    )


def fetch(query: str, per_page: int = 100, pages: int = 1, client: httpx.Client | None = None) -> list[dict]:
    out = []
    for page in range(1, pages + 1):
        params = {"search": query, "per-page": per_page, "page": page, "select": SELECT,
                  "filter": "publication_year:>1969,has_abstract:true"}
        if os.environ.get("OPENALEX_API_KEY"):  # optional free key from openalex.org (own daily budget)
            params["api_key"] = os.environ["OPENALEX_API_KEY"]
        for attempt in range(4):
            try:
                r = client.get(API, params=params, timeout=40)
                if r.status_code == 429:
                    if "daily_budget" in r.text:
                        raise RuntimeError("OpenAlex daily budget exhausted — set OPENALEX_API_KEY or retry after midnight UTC; registry so far is kept.")
                    time.sleep(3 * (attempt + 1)); continue
                r.raise_for_status()
                out.extend(r.json().get("results", []))
                break
            except httpx.HTTPError:
                time.sleep(2 * (attempt + 1))
        time.sleep(0.15)
    return out


QUOTA_STOP = [False]


def _save(path: Path, reg: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in reg.values():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def collect(pages_per_query: int = 1, per_page: int = 60) -> dict:
    reg_path = RESEARCH / "source_registry" / "registry.jsonl"
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict] = {}
    if reg_path.exists():
        for ln in reg_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln); existing[r["openalex_id"]] = r
    seen_titles = {norm_title(r["title"]) for r in existing.values()}
    seen_dois = {r["doi"].lower() for r in existing.values() if r.get("doi")}
    added = 0
    with httpx.Client(headers={"User-Agent": UA}) as client:
        for domain, qs in QUERIES.items():
            for q in qs:
                try:
                    works = fetch(q, per_page=per_page, pages=pages_per_query, client=client)
                except RuntimeError as e:
                    print(f"[stop] {e}")
                    works = []
                    QUOTA_STOP[0] = True
                if QUOTA_STOP[0]:
                    break
                for w in works:
                    rec = to_record(w, domain, q)
                    if not rec or rec["openalex_id"] in existing:
                        continue
                    nt = norm_title(rec["title"])
                    if nt in seen_titles or (rec["doi"] and rec["doi"].lower() in seen_dois):
                        continue
                    existing[rec["openalex_id"]] = rec; seen_titles.add(nt)
                    if rec["doi"]:
                        seen_dois.add(rec["doi"].lower())
                    added += 1
                print(f"[{domain}] {q!r}: {len(works)} fetched, registry={len(existing)}", flush=True)
                _save(reg_path, existing)  # incremental: an interrupted run keeps what it fetched
            if QUOTA_STOP[0]:
                break
    _save(reg_path, existing)
    return dict(total=len(existing), added=added)


if __name__ == "__main__":
    print(collect())
