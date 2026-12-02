"""Central filesystem locations (override root with KAIKAU_ROOT)."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("KAIKAU_ROOT", Path(__file__).resolve().parents[3]))
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"
MODELS = ROOT / "models"
FORECAST_MODELS = MODELS / "forecasting"
REPORTS = ROOT / "reports"
KNOWLEDGE_BASE = ROOT / "backend" / "knowledge_base"
RESEARCH = ROOT / "backend" / "research"
INDEX_DIR = MODELS / "rag_index"            # local full index (build target; git-ignored, may hold licensed text)
DIST_INDEX_DIR = MODELS / "rag_index_dist"  # redistributable index (committed to git)


def active_index_dir() -> Path:
    """Local full index if built, otherwise the redistributable one shipped with the repo
    (KAIKAU_INDEX_DIR overrides)."""
    if os.environ.get("KAIKAU_INDEX_DIR"):
        return Path(os.environ["KAIKAU_INDEX_DIR"])
    return INDEX_DIR if (INDEX_DIR / "chunks.jsonl").exists() else DIST_INDEX_DIR
