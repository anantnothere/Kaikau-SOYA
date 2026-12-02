"""Document loaders → normalised `Doc` records for chunking.

Supported: curated knowledge-base Markdown (front matter), research registry (JSONL),
licensed report page text (local only), model-evaluation Markdown, and generic
PDF / DOCX / XLSX / CSV / HTML / TXT files dropped into data/external/documents/.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.core.paths import EXTERNAL, KNOWLEDGE_BASE, PROCESSED, REPORTS, RESEARCH

# map registry/KB domains → retrieval collections
COLLECTION_OF = {
    "biology": "biology", "genetics": "biology",
    "biochemistry": "biochemistry", "proteins": "protein_science", "nutrition": "nutrition",
    "flavour_science": "flavour_science", "food_processing": "food_processing", "fermentation": "food_processing",
    "food_innovation": "food_innovation", "ingredients": "food_innovation", "food_safety": "food_processing",
    "indian_mandi_market": "indian_agri_markets", "commodity_economics": "commodity_economics",
    "price_modelling": "price_modelling",
}
COLLECTIONS = sorted(set(COLLECTION_OF.values()))

TIER = {  # source-quality hierarchy (lower = stronger)
    "meta-analysis": 1, "government database": 1, "regulation": 1, "intergovernmental report": 1,
    "peer-reviewed review": 2, "review": 2, "peer-reviewed article": 2, "article": 2,
    "academic book": 3, "book": 3, "book-chapter": 3, "technical book": 3, "government report": 2,
    "government research institute": 2, "government platform": 2, "curated_synthesis": 2,
    "industry association": 4, "commercial market research": 4, "report": 3, "dissertation": 4,
    "preprint": 5, "model_report": 2, "user_document": 4,
}


@dataclass
class Doc:
    doc_id: str
    text: str
    collection: str
    title: str
    source_type: str
    year: int | None = None
    citation: dict = field(default_factory=dict)
    redistributable: bool = True


def _front_matter(md: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n", md, re.S)
    if not m:
        return {}, md
    meta = {}
    for ln in m.group(1).splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            v = v.strip()
            if v.startswith("[") and v.endswith("]"):
                v = [x.strip() for x in v[1:-1].split(",") if x.strip()]
            meta[k.strip()] = v
    return meta, md[m.end():]


def load_references() -> dict:
    return json.loads((KNOWLEDGE_BASE / "references.json").read_text(encoding="utf-8"))


def load_knowledge_base() -> list[Doc]:
    refs = load_references()
    docs = []
    for p in sorted(KNOWLEDGE_BASE.rglob("*.md")):
        meta, body = _front_matter(p.read_text(encoding="utf-8"))
        dom = meta.get("domain", p.parent.name)
        docs.append(Doc(doc_id=f"kb:{p.relative_to(KNOWLEDGE_BASE).as_posix()}", text=body,
                        collection=COLLECTION_OF.get(dom, dom), title=meta.get("title", p.stem),
                        source_type="curated_synthesis",
                        citation={"kind": "kb", "file": p.relative_to(KNOWLEDGE_BASE).as_posix(),
                                  "refs": {r: refs.get(r) for r in meta.get("refs", []) if r in refs},
                                  "evidence": meta.get("evidence")}))
    ing = KNOWLEDGE_BASE / "ingredients" / "ingredients.json"
    if ing.exists():
        for it in json.loads(ing.read_text(encoding="utf-8"))["ingredients"]:
            txt = "\n".join(f"{k}: {', '.join(v) if isinstance(v, list) else v}" for k, v in it.items() if k not in ("id",))
            docs.append(Doc(doc_id=f"ingredient:{it['id']}", text=txt, collection="food_innovation",
                            title=f"Ingredient: {it['name']}", source_type="curated_synthesis",
                            citation={"kind": "kb", "file": "ingredients/ingredients.json",
                                      "refs": {r: refs.get(r) for r in it.get("refs", []) if r in refs}}))
    return docs


def load_registry() -> list[Doc]:
    path = RESEARCH / "source_registry" / "registry.jsonl"
    if not path.exists():
        return []
    docs = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if not r.get("abstract"):
            continue
        authors = r.get("authors") or []
        au = (authors[0] + (" et al." if len(authors) > 1 else "")) if authors else "Unknown"
        docs.append(Doc(doc_id=f"oa:{r['openalex_id'].rsplit('/', 1)[-1]}",
                        text=f"{r['title']}\n\n{r['abstract']}", collection=COLLECTION_OF.get(r["domain"], r["domain"]),
                        title=r["title"], source_type=r.get("publication_type", "article"), year=r.get("year"),
                        citation={"kind": "paper", "title": r["title"], "authors": au, "year": r.get("year"),
                                  "venue": r.get("venue"), "doi": r.get("doi"), "url": r.get("url"),
                                  "cited_by": r.get("cited_by", 0), "verified": r.get("crossref_verified"),
                                    "source_db": r.get("source_db", "OpenAlex")},
                        redistributable=bool(r.get("is_oa"))))
    return docs


def load_reports() -> list[Doc]:
    """Licensed Agriwatch page text — indexed locally, never redistributed."""
    path = PROCESSED / "report_text.jsonl"
    if not path.exists():
        return []
    docs = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        text = re.sub(r"for \S+@\S+ use only|www\.agriwatch\.com", "", r["text"])
        # drop pages that are mostly numbers (chart axes / tables already parsed)
        words = re.findall(r"[A-Za-z]{3,}", text)
        if len(words) < 40:
            continue
        docs.append(Doc(doc_id=f"report:{r['report']}#p{r['page']}", text=text, collection="indian_agri_markets",
                        title=f"Agriwatch Oil Seed & Oil Meal Monthly ({r['report_month']}) p.{r['page']}",
                        source_type="commercial market research", year=int(r["report_month"][:4]),
                        citation={"kind": "report", "report": r["report"], "page": r["page"], "report_month": r["report_month"]},
                        redistributable=False))
    return docs


def load_model_docs() -> list[Doc]:
    docs = []
    for p in list((REPORTS / "model_evaluation").glob("*.md")) + list((REPORTS / "data_quality").glob("*.md")):
        docs.append(Doc(doc_id=f"model:{p.name}", text=p.read_text(encoding="utf-8"), collection="price_modelling",
                        title=p.stem.replace("_", " ").title(), source_type="model_report",
                        citation={"kind": "model_report", "file": f"reports/{p.parent.name}/{p.name}"}))
    return docs


def load_user_documents() -> list[Doc]:
    """Generic extraction for files dropped in data/external/documents/<collection>/..."""
    root = EXTERNAL / "documents"
    docs = []
    if not root.exists():
        return docs
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        coll = p.relative_to(root).parts[0] if len(p.relative_to(root).parts) > 1 else "food_processing"
        text = extract_any(p)
        if text and len(text) > 200:
            docs.append(Doc(doc_id=f"user:{p.name}", text=text, collection=COLLECTION_OF.get(coll, coll), title=p.stem,
                            source_type="user_document", citation={"kind": "user_document", "file": p.name},
                            redistributable=False))
    return docs


def extract_any(p: Path) -> str:
    suf = p.suffix.lower()
    try:
        if suf == ".pdf":
            import pymupdf
            return "\n".join(pg.get_text() for pg in pymupdf.open(p))
        if suf == ".docx":
            import zipfile
            xml = zipfile.ZipFile(p).read("word/document.xml").decode("utf8", "ignore")
            return re.sub(r"<[^>]+>", " ", xml.replace("</w:p>", "\n"))
        if suf in (".xlsx", ".xls", ".csv"):
            import pandas as pd
            frames = pd.read_excel(p, sheet_name=None) if suf != ".csv" else {"csv": pd.read_csv(p)}
            return "\n\n".join(f"## {k}\n{v.head(500).to_markdown(index=False)}" for k, v in frames.items())
        if suf in (".html", ".htm"):
            return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", p.read_text(encoding="utf-8", errors="ignore")))
        if suf in (".md", ".txt"):
            return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""
    return ""


def load_all(include_reports: bool = True) -> list[Doc]:
    docs = load_knowledge_base() + load_registry() + load_model_docs() + load_user_documents()
    if include_reports:
        docs += load_reports()
    return docs
