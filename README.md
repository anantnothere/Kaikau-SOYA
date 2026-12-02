# Kaikau SOYA

**Your intelligent companion for soybean science, market intelligence and food innovation** — a product of Kaikau.

One-page AI chat (Next.js) backed by a FastAPI agent with 10 tools: a soybean price-forecasting engine trained on the supplied Agriwatch reports, a hybrid-search RAG knowledge base of soybean science, and food-innovation / nutrition / cost tools.

| | |
|---|---|
| Frontend | Next.js 15 · TypeScript · Tailwind · Recharts · react-markdown + KaTeX — streaming chat, tables, citations, forecast chart, new chat, mobile-ready |
| Backend | FastAPI · SSE streaming · Claude (`claude-opus-5-5`) tool-use loop · offline evidence mode without a key |
| Forecasting | Walk-forward benchmark of 14 models; ARIMA / Naive selected per horizon; conformal intervals; SHAP |
| RAG | BGE-small + FAISS dense · BM25 · RRF fusion · cross-encoder rerank · source-tier prior · 10 collections |
| Research | Europe PMC / OpenAlex collectors, Crossref DOI verification, de-duplication, reliability tiers |

See **RESULTS.md** for the measured numbers (sources, model accuracy, retrieval evaluation).

---

## Quick start (Windows PowerShell; macOS/Linux equivalents are the same commands)

Prerequisites: Python 3.12, Node.js 20+.

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy ..\.env.example ..\.env      # optional: add ANTHROPIC_API_KEY
uvicorn app.main:app --port 8000
```

```powershell
cd frontend
npm install
npm run build
npm start                          # http://localhost:3000
```

The shipped package already contains the processed price data, trained forecast models and a redistributable RAG index, so the app runs immediately. The first query downloads the embedding model (`BAAI/bge-small-en-v1.5`, ~130 MB) and the reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, ~90 MB) from Hugging Face.

Set `NEXT_PUBLIC_API_URL` in `frontend/.env.local` if the API is not on `http://localhost:8000`.

### With and without an API key

| Feature | No key (offline evidence mode) | `ANTHROPIC_API_KEY` set |
|---|---|---|
| Price forecast, chart, intervals, drivers | ✓ | ✓ |
| Mandi snapshot, seasonality, spreads | ✓ | ✓ |
| Retrieval with citations | ✓ (passages shown directly) | ✓ (synthesised answer with inline [n] citations) |
| Nutrition tables, ingredient profiles, cost calculator | ✓ | ✓ |
| Conversational, multi-step reasoning; Food Innovation mode R&D plans | — | ✓ |

The header badge shows the mode ("AI online" / "Evidence mode").

---

## Rebuilding everything

```powershell
.\scripts\build_all.ps1                 # prices (needs data\raw PDFs) + research + RAG + eval + tests
.\scripts\build_all.ps1 -SkipPrices     # research registry + RAG index only
```

### Rebuilding the vector database

```powershell
cd backend
python -m research.crawlers.europepmc_collector --pages 2      # ~15–40 min; parallel: --shard a --domains biology genetics … then --merge
python -m research.crawlers.openalex_collector                  # optional; set OPENALEX_API_KEY (free)
python -m research.quality_control.qc --crossref-sample 400     # dedup, validation, DOI verification
python -m rag.retrieval.engine --build                          # local index (includes licensed report text if present)
python -m rag.retrieval.engine --query "glycinin gelation"      # smoke test
```

The repository ships `models/rag_index_dist` (built with `--dist`), used automatically until you build a local `models/rag_index` (git-ignored, because it can contain licensed report text). It holds redistributable sources only (curated knowledge base, model reports, open-access abstracts). Closed-access abstracts are stripped from the committed registry; re-running the collector restores them locally — do not commit that full `registry.jsonl`.

### Adding your own documents

Drop PDF/DOCX/XLSX/CSV/HTML/MD files into `data/external/documents/<collection>/` (collections: biology, biochemistry, protein_science, nutrition, flavour_science, food_processing, food_innovation, indian_agri_markets, commodity_economics, price_modelling) and rebuild the index.

### Adding price data

- New Agriwatch monthly reports → `data/raw/`, add the chart page to `CHART_SPECS` in `backend/ml/ingestion/agriwatch_reports.py`, then run the price pipeline.
- AGMARKNET / eNAM exports → `data/external/agmarknet/`, run `python -m ml.ingestion.agmarknet_csv` (enables mandi-level modelling).

---

## Tests

```powershell
cd backend
python -m pytest tests -q          # data, features (leakage), forecasting, tools, routing, API, mocked LLM loop, RAG
python -m tests.eval_questions     # 120-question routing + retrieval evaluation → reports/rag_evaluation.md
```

## Deployment

- **API**: any container host. `uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2`. Set `KAIKAU_CORS_ORIGINS` to the web origin and `ANTHROPIC_API_KEY` as a secret. Disable proxy buffering for `/api/chat` (SSE); the response sets `X-Accel-Buffering: no`.
- **Web**: `npm run build && npm start`, or deploy `frontend/` to any Next.js host with `NEXT_PUBLIC_API_URL` pointing at the API.
- Keep `models/` and `data/processed/` with the API (read-only at runtime).

## Project layout

```
backend/
  app/            FastAPI app, agent (Claude loop + offline mode), 10 tools, config
  ml/             ingestion (PDF annexure + chart digitiser, AGMARKNET CSV), features, benchmark, training, forecaster, reports
  rag/            loaders, chunking, embeddings, retrieval (FAISS+BM25+RRF), reranking, citations
  research/       Europe PMC + OpenAlex collectors, QC, source registry
  knowledge_base/ curated syntheses (8 domains), 30 verified references, 20 ingredient profiles
  tests/          pytest suite + 120-question evaluation set
frontend/         Next.js one-page chat (Kaikau violet theme)
data/processed/   price datasets derived from the supplied reports
models/           forecasting models (versioned) + RAG index
reports/          data quality, EDA, model evaluation, research QC, RAG evaluation
docs/             ARCHITECTURE.md, API.md
scripts/          build_all.ps1, package.py
```

## Data, licensing and honesty notes

- Price data come from the five user-supplied **Agriwatch "Oil Seed and Oil Meal Monthly"** reports (Oct-2022 … Nov-2026). These are licensed commercial reports: the PDFs and their extracted text are **not** included in this package. The derived numeric series in `data/processed/` are for the licensee's internal use.
- The dense daily series covers **Indore plant delivery** only (digitised from report charts, 2021-05-31 → 2026-09-30) plus exact annexure quotes for 8 centres (12 plant/mandi series) on 17 dates. All prices are historical — the latest observation is 31-Oct-2026. Nothing in the app is a live price.
- Forecasts beyond one week are statistically indistinguishable from "no change"; the app says so.
- Every citation shown comes from stored metadata of a retrieved source; the curated references were checked against Crossref.
