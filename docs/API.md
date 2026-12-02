# Kaikau SOYA — API reference

Base URL: `http://localhost:8000` · Interactive docs: `/docs` (Swagger) · `/redoc`

## POST /api/chat — streaming answer

Request:

```json
{ "messages": [
    { "role": "user", "content": "Forecast soybean prices for the next 15 days" }
] }
```

- `messages`: chat history (`user` / `assistant`), last one must be a non-empty `user` message, ≤ 12,000 characters. Leading assistant turns are dropped. The server keeps the last 40 messages.
- Errors: `422` invalid body, `413` message too long.

Response: `text/event-stream`. Each event is one line `data: {json}` followed by a blank line.

| `type` | Fields | Meaning |
|---|---|---|
| `status` | `text` | progress / mode message |
| `tool` | `name`, `input` | a tool is being executed |
| `forecast` | `data` (see `/api/forecast`) | render the forecast chart |
| `text` | `delta` | next chunk of the Markdown answer |
| `citations` | `items[]` (`label`, `url`, `doi`, `year`, `type`, `verified`) | sources retrieved during the answer |
| `error_note` | `message` | LLM failed; answer continues in offline evidence mode |
| `error` | `message` | unrecoverable error |
| `done` | `mode` (`llm` / `offline` / `error`), `model` | end of stream |

Example (PowerShell):

```powershell
Invoke-WebRequest -Method Post -Uri http://localhost:8000/api/chat -ContentType "application/json" -Body '{"messages":[{"role":"user","content":"What is glycinin?"}]}' | Select-Object -ExpandProperty Content
```

## GET /api/health

LLM availability (`llm.available`, `llm.mode`), active forecast model version, RAG index statistics.

## GET /api/forecast?horizon_days=15&market=Indore

`horizon_days` 1–30. Returns:

- `last_observation` `{date, price, source}` — historical, never live
- `anchors` — for 1d/7d/15d/30d: `point`, `lo80`, `hi80`, `lo95`, `hi95` (₹/qtl), `model`, `wf_MAE`, `skill_vs_naive_pct`
- `path[]` — business-day path to the requested horizon (interpolated between anchors)
- `history[]` — last 90 observations with `source` (`digitized_chart`, `bridged_interpolation`, `annexure_exact`)
- `drivers[]` — SHAP attributions from the diagnostic LightGBM model
- `disclosures[]`, `market_note` (for non-Indore markets), `model_version`

## GET /api/market/snapshot?centre=Kota

Latest historical spot prices for the 8 Agriwatch centres (12 plant/mandi series), seasonality, volatility, spreads vs Indore plant, and (with `centre`) that centre's quote history.

## GET /api/tools · POST /api/tools/{name}

List the 10 tools; call one directly with a JSON body of its arguments (schemas in `backend/app/tools/registry.py`, also visible to Claude as tool definitions).

| Tool | Purpose |
|---|---|
| `soybean_scientific_research` | hybrid RAG search over the knowledge base and paper registry, filterable by collection |
| `soybean_price_forecast` | Indore plant price forecast with intervals, accuracy and drivers |
| `mandi_market_analysis` | historical snapshot, seasonality, volatility, spreads, centre history |
| `soybean_nutrition_analyzer` | composition by product form (as-is and dry basis) or for a formulation |
| `soybean_ingredient_explorer` | 20 soybean-derived ingredients: production, functionality, uses, limits |
| `soybean_food_product_developer` | product concept evaluation scaffold + evidence |
| `soybean_processing_advisor` | processing / flavour / safety evidence |
| `soybean_cost_calculator` | formulation cost per kg / unit from user-supplied prices (never invents prices) |
| `soybean_research_citations` | ranked list of papers with DOI links |
| `soybean_market_explainer` | market-driver explanations (MSP, crush, meal exports, edible oil, monsoon) |
