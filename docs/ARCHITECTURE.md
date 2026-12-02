# Kaikau SOYA — architecture

```
 Browser (Next.js 15, one page)                         FastAPI (backend/app)
 ┌─────────────────────────────┐   POST /api/chat     ┌──────────────────────────────────────┐
 │ chat · markdown/KaTeX       │ ───────────────────▶ │ routes.py  →  agents/agent.py        │
 │ forecast chart (Recharts)   │ ◀── SSE events ───── │   ├─ LLM mode: Claude tool-use loop  │
 │ citations · new chat        │                      │   └─ offline mode: router.plan()     │
 └─────────────────────────────┘                      │ tools/registry.py (10 tools)         │
                                                      └──────┬───────────────┬───────────────┘
                                                             │               │
                         ┌───────────────────────────────────┘               └────────────────────────┐
                         ▼                                                                            ▼
        RAG (backend/rag)                                                      Forecasting (backend/ml)
  loaders → chunker → BGE-small + FAISS                                 Agriwatch PDFs → annexure parser + chart digitiser
                     + BM25 → RRF fusion                                → indore_plant_daily.csv → features (no look-ahead)
                     → cross-encoder rerank                             → walk-forward benchmark (14 models) → selection rule
                     → tier prior, ≤2 chunks/doc                        → models/forecasting/<version>/ → forecaster.forecast()
  sources: curated KB (8 docs, 30 refs), paper registry
  (Europe PMC / OpenAlex abstracts), local licensed reports,
  model reports, user documents (data/external/documents)
```

## Agent

- **LLM mode** (`ANTHROPIC_API_KEY` set): `AsyncAnthropic().messages.stream` with the 10 tool schemas, `claude-opus-5-5` (configurable), `output_config.effort`, adaptive thinking (model default). Each round streams text deltas to the browser; tool calls run in parallel threads; assistant content (incl. thinking blocks) is appended back unchanged; `pause_turn` continues, `refusal` stops politely. Optional server-side refusal fallbacks (beta). Max 6 tool rounds, then a forced final answer.
- **Food Innovation mode** is added to the system prompt when the router detects product-development intent.
- **Offline evidence mode** (no key, or LLM error): the deterministic router chooses ≤4 tools and the answer is composed only from tool outputs (forecast tables, snapshots, composition tables, retrieved passages with citations). Nothing is generated, so nothing can be invented.
- Citations shown in the UI come exclusively from retrieved chunk metadata.

## Forecasting pipeline

1. `ml/ingestion/agriwatch_reports.py` — exact annexure spot prices (8 centres (12 plant/mandi series), plant/mandi) and pixel digitisation of the Indore plant price chart (colour mask → ₹ axis fitted from tick labels → date axis from first/last labels). Gradient-coloured lines are handled.
2. `ml/preprocessing/build_dataset.py` — merges overlapping report windows (median), business-day index, ≤5-day interpolation (flagged); exact quotes are kept separately (not spliced) and are used for calibration and for bridging beyond the chart end.
3. `ml/feature_engineering/features.py` — lags, returns, rolling stats, MA crosses, calendar/kharif flags, price-to-MSP, arrivals. Targets: log return at 1/5/11/22 business days (≈1/7/15/30 calendar days). A test perturbs future prices and checks past features are unchanged.
4. `ml/models/benchmark.py` — expanding-window walk-forward from 2023-01-02, origins every 5 days, ML refit every 40 days, online split-conformal intervals. Models: Naive, Drift, MA(21), Seasonal naive, ARIMA (AIC-selected on pre-test data), SARIMAX+Fourier, Ridge, RF, ExtraTrees, GBR, XGBoost, LightGBM, CatBoost, ensemble.
5. `ml/forecasting/train_final.py` — per horizon, lowest walk-forward MAE wins, but a non-naive model must beat naive by ≥1%. Saves config, feature schema, metrics, residual quantiles and a diagnostic LightGBM for SHAP.
6. `ml/evaluation/model_report.py` — `reports/model_evaluation/model_comparison.md` with plots.

## RAG

- Collections: biology, biochemistry, protein_science, nutrition, flavour_science, food_processing, food_innovation, indian_agri_markets, commodity_economics, price_modelling.
- Source tiers: 1 meta-analysis/systematic review · 2 review · 3 journal article · 4 curated synthesis/government · 5 commercial/other. A small tier prior is added after reranking.
- Licensing: paper abstracts are stored as metadata; the distributable registry export keeps abstracts only for open-access works. Licensed Agriwatch report text is indexed **locally only** and excluded from the ZIP.

## Research pipeline

`research/crawlers/europepmc_collector.py` and `openalex_collector.py` (same query map, same record schema, incremental saves, parallel shards) → `research/quality_control/qc.py` (dedup by DOI/title, metadata validation, Crossref DOI verification with title similarity, tiering, curated-reference check) → `registry.jsonl` + `registry_export.csv` + `reports/research/research_qc_report.md`.
