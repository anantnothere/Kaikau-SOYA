import os
import sys
from pathlib import Path

# run without any LLM key so tests are deterministic and free
os.environ["KAIKAU_LLM_PROVIDER"] = "none"
os.environ.setdefault("KAIKAU_DISABLE_RERANK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
