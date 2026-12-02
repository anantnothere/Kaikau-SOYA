"""Build SOYINTEL_COMPLETE.zip — the distributable Kaikau SOYA package.

Excludes: licensed Agriwatch PDFs and their extracted text, the local RAG index (replaced by the
redistributable-only index in models/rag_index_dist), closed-access abstracts (registry is
sanitised), secrets (.env), dependencies/build caches (node_modules, .next, __pycache__), temp files.
Fails if anything that looks like an API key or e-mail address is found.

Run from the project root:  python scripts/package.py [--out ../SOYINTEL_COMPLETE.zip]
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "SOYINTEL_COMPLETE/"

EXCLUDE_DIRS = {"node_modules", ".next", "__pycache__", ".pytest_cache", "catboost_info", ".git", ".claude", ".venv", "venv"}
EXCLUDE_PATHS = [
    "data/raw/*",                                   # licensed PDFs
    "data/processed/report_text.jsonl",             # licensed report text
    "data/external/documents/*",                    # user-supplied documents
    "models/rag_index/*",                           # local index may contain licensed text
    "models/rag_index_dist/*",                      # added separately as models/rag_index
    "backend/research/source_registry/registry.jsonl",  # added sanitised
    "backend/research/source_registry/registry_*.jsonl",
    "reports/*_log.txt", "reports/epmc_*", "reports/openalex_log.txt",   # run logs (reproducible, noisy)
    ".env", "*/.env", "*.env.local", "*.tmp", "*.err", "*.pyc", "*.log", "frontend/tsconfig.tsbuildinfo",
]
SECRET_RE = re.compile(rb"sk-ant-[A-Za-z0-9_\-]{10,}|ANTHROPIC_API_KEY[ \t]*=[ \t]*[^\s#]{8,}|api_key=[A-Za-z0-9]{16,}")
EMAIL_RE = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(?:com|in|org|net|co)\b")
EMAIL_OK = {b"noreply@anthropic.com"}
TEXT_EXT = {".py", ".ts", ".tsx", ".md", ".json", ".jsonl", ".csv", ".txt", ".ps1", ".mjs", ".css", ".example", ".toml", ".yml"}


def excluded(rel: str) -> bool:
    parts = rel.split("/")
    if any(p in EXCLUDE_DIRS for p in parts):
        return True
    return any(fnmatch.fnmatch(rel, pat) for pat in EXCLUDE_PATHS)


def sanitised_registry() -> bytes:
    src = ROOT / "backend/research/source_registry/registry.jsonl"
    out = io.StringIO()
    n = stripped = 0
    if src.exists():
        for ln in src.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln); n += 1
            if not r.get("is_oa"):
                r["abstract"] = None; r["abstract_stripped"] = "closed-access: re-fetch with the collectors"
                stripped += 1
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"registry: {n} records, {stripped} closed-access abstracts stripped")
    return out.getvalue().encode("utf-8")


def main(out: Path, git: bool = False) -> None:
    global PREFIX
    if git:
        PREFIX = "kaikau-soya/"
    files: list[tuple[str, bytes]] = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if excluded(rel):
            continue
        files.append((rel, p.read_bytes()))
    files.append(("backend/research/source_registry/registry.jsonl", sanitised_registry()))
    dist = ROOT / "models/rag_index_dist"
    if not (dist / "chunks.jsonl").exists():
        raise SystemExit("models/rag_index_dist missing — run: python -m rag.retrieval.engine --dist ../models/rag_index_dist")
    for p in sorted(dist.iterdir()):
        # git layout: keep models/rag_index_dist (committed); models/rag_index is git-ignored local output
        files.append((f"models/{'rag_index_dist' if git else 'rag_index'}/{p.name}", p.read_bytes()))
    big = [(rel, len(d) / 1e6) for rel, d in files if len(d) > 50e6]
    if git and big:
        raise SystemExit(f"files over GitHub's 50 MB warning limit: {big}")

    problems = []
    for rel, data in files:
        if Path(rel).suffix.lower() in TEXT_EXT or rel.endswith(".example"):
            if SECRET_RE.search(data):
                problems.append(f"possible secret in {rel}")
            for m in set(EMAIL_RE.findall(data)) - EMAIL_OK:
                problems.append(f"e-mail address in {rel}: {m.decode(errors='replace')}")
        if rel.lower().endswith(".pdf"):
            problems.append(f"PDF in package: {rel}")
    if problems:
        raise SystemExit("Refusing to package:\n  " + "\n  ".join(problems[:40]))

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for rel, data in files:
            z.writestr(PREFIX + rel, data)
    with zipfile.ZipFile(out) as z:   # verify
        bad = z.testzip()
        assert bad is None, f"corrupt member {bad}"
        names = z.namelist()
    size = out.stat().st_size / 1e6
    print(f"wrote {out} — {len(names)} files, {size:.1f} MB, integrity OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--git", action="store_true", help="repository layout (kaikau-soya/, .gitignore-consistent)")
    a = ap.parse_args()
    main(a.out or ROOT.parent / ("kaikau-soya-git.zip" if a.git else "SOYINTEL_COMPLETE.zip"), a.git)
