"""The 10 Kaikau SOYA tools: JSON schemas (for Claude tool use) + Python executors.

Every executor returns a JSON-serialisable dict. Large/structured payloads that the UI
renders (forecast charts, citations) are also surfaced to the frontend via `ui` keys.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import pandas as pd

from app.core.paths import KNOWLEDGE_BASE, PROCESSED
from app.tools.composition import COMPOSITION, formulation_nutrition, lookup

# ------------------------------------------------------------------ shared resources
_retriever = None
_retriever_error = None


def retriever():
    global _retriever, _retriever_error
    if _retriever is None and _retriever_error is None:
        try:
            from rag.retrieval.engine import Retriever
            _retriever = Retriever()
        except Exception as e:  # index missing etc. — degrade gracefully
            _retriever_error = str(e)
    return _retriever


def _search(query: str, collections: list[str] | None, k: int = 6, min_year: int | None = None) -> dict:
    r = retriever()
    if r is None:
        return {"error": f"Knowledge base unavailable: {_retriever_error}", "passages": []}
    hits = r.search(query, k=k, collections=collections, min_year=min_year)
    return {"passages": [dict(ref=i + 1, title=h["title"], section=h["section"], collection=h["collection"],
                              year=h["year"], quality_tier=h["quality_tier"], relevance=h["score"],
                              text=h["text"][:1600], citation=h["citation"]) for i, h in enumerate(hits)],
            "retrieval": {"dense+bm25+rrf": True, "reranker": bool(r.reranker and r.reranker.available),
                          "collections": collections or "all"}}


@lru_cache(maxsize=1)
def _eda() -> dict:
    p = PROCESSED / "eda_summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


@lru_cache(maxsize=1)
def _exact() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "spot_prices_exact.csv", parse_dates=["date"])


@lru_cache(maxsize=1)
def _ingredients() -> list[dict]:
    return json.loads((KNOWLEDGE_BASE / "ingredients" / "ingredients.json").read_text(encoding="utf-8"))["ingredients"]


def latest_soy_price() -> dict:
    ex = _exact()
    ind = ex[(ex.centre == "Indore") & (ex.market_type == "Plant")].sort_values("date").iloc[-1]
    return dict(date=str(ind.date.date()), inr_per_qtl=float(ind.price_inr_qtl), inr_per_kg=round(ind.price_inr_qtl / 100, 2),
                source="Agriwatch annexure (exact), Indore plant delivery")


# ------------------------------------------------------------------ executors
def t_scientific_research(query: str, collections: list[str] | None = None, k: int = 6) -> dict:
    return _search(query, collections, k)


def t_price_forecast(horizon_days: int = 15, market: str = "Indore") -> dict:
    from ml.forecasting.forecaster import forecast
    try:
        f = forecast(int(horizon_days))
    except FileNotFoundError:
        return {"error": "Forecast model not trained. Run scripts/build_all.ps1 (ml.models.benchmark + ml.forecasting.train_final)."}
    m = (market or "Indore").strip().lower()
    if not m.startswith("indore"):
        ex = _exact()
        ex = ex[ex.centre.str.lower().str.startswith(m.split()[0])]
        spreads = _eda().get("mandi_spread_vs_indore_plant", {})
        cand = {k: v for k, v in spreads.items() if k.lower().startswith(m.split()[0])}
        f["market_note"] = (
            f"A dense price series exists only for Indore plant delivery. '{market}' has only {len(ex)} exact snapshot quotes; "
            "an indicative level = Indore forecast + historical mean spread is given, with the spread's own uncertainty."
            if cand else f"No data for '{market}'. Forecast shown is for Indore plant delivery.")
        f["indicative_spreads_vs_indore"] = cand
    f["ui"] = "forecast_chart"
    return f


def t_mandi_market_analysis(focus: str = "overview", centre: str | None = None) -> dict:
    e = _eda()
    ex = _exact()
    latest = ex[ex.date == ex.date.max()]
    out: dict[str, Any] = {
        "data_period": e.get("period"), "latest_snapshot_date": str(ex.date.max().date()),
        "latest_snapshot": latest[["centre", "market_type", "state", "price_inr_qtl"]].sort_values("price_inr_qtl", ascending=False).to_dict("records"),
        "note": "Prices are historical snapshots from user-supplied Agriwatch reports — not live. Unit INR/quintal.",
    }
    if focus in ("overview", "seasonality"):
        out["monthly_seasonality_pct_dev_from_marketing_year_mean"] = e.get("monthly_seasonality_pct")
        out["avg_month_on_month_change_pct"] = e.get("avg_mom_change_pct")
    if focus in ("overview", "volatility", "trend"):
        out["yearly_stats"] = e.get("yearly"); out["annualised_vol_pct_by_year"] = e.get("vol_by_year_pct")
        out["structural_breaks"] = e.get("change_points"); out["descriptive"] = e.get("descriptive")
        s = pd.read_csv(PROCESSED / "indore_plant_daily.csv", parse_dates=["date"]).set_index("date")["price"]
        out["indore_recent_monthly_mean"] = {str(k.date())[:7]: round(v) for k, v in s.resample("ME").mean().iloc[-12:].items()}
    if focus in ("overview", "mandi_comparison", "best_mandi"):
        out["mean_spread_vs_indore_plant"] = e.get("mandi_spread_vs_indore_plant")
        out["best_mandi_caveat"] = ("Ranking is based on ≤17 snapshot dates. A forward-looking 'best mandi next week' "
                                    "prediction is NOT statistically supported by this dataset; it shows historical relative pricing only. "
                                    "Net realisation must also subtract transport, commission and mandi fees.")
    if centre:
        c = ex[ex.centre.str.lower().str.contains(centre.lower().split()[0])]
        out["centre_history"] = c[["date", "market_type", "price_inr_qtl", "report"]].assign(date=lambda d: d.date.astype(str)).to_dict("records")
    return out


NUTRITION_FORMS = {
    "raw": "whole soybean", "seed": "whole soybean", "whole": "whole soybean", "roasted": "roasted soybean",
    "flour": "full-fat soy flour", "defatted": "defatted soy flour", "concentrate": "soy protein concentrate",
    "spc": "soy protein concentrate", "isolate": "soy protein isolate", "spi": "soy protein isolate",
    "tvp": "textured soy protein", "chunks": "textured soy protein", "milk": "soymilk", "tofu": "tofu (firm)",
}


def t_nutrition_analyzer(product_form: str = "whole soybean", question: str | None = None, formulation: list[dict] | None = None,
                         final_moisture_pct: float | None = None) -> dict:
    out: dict[str, Any] = {}
    if formulation:
        out["formulation_estimate"] = formulation_nutrition(formulation, final_moisture_pct)
    pf = product_form.lower()
    key = next((v for k, v in NUTRITION_FORMS.items() if k in pf), None) or lookup(pf)[0] or "whole soybean"
    c = COMPOSITION[key]
    out["composition_per_100g_as_is"] = dict(product_form=key, moisture=c[0], protein=c[1], fat=c[2], carbohydrate=c[3],
                                             fibre=c[4], kcal=c[5], source=c[6],
                                             protein_dry_basis=round(c[1] / (1 - c[0] / 100), 1) if c[0] < 100 else None)
    out["evidence"] = _search(question or f"nutritional composition of {key} protein quality antinutrients processing effects",
                              ["nutrition", "protein_science", "biochemistry"], k=5)
    out["rules"] = "Always state product form and moisture basis; raw ≠ cooked ≠ processed ingredient."
    return out


def t_ingredient_explorer(ingredient: str | None = None, application: str | None = None) -> dict:
    ings = _ingredients()
    if ingredient:
        q = ingredient.lower()
        sel = [i for i in ings if q in i["name"].lower() or q in i["id"]] or [i for i in ings if any(w in i["name"].lower() for w in q.split())]
    else:
        sel = ings
    if application:
        a = application.lower()
        sel = [i for i in sel if any(a in x.lower() or x.lower() in a for x in i.get("applications", []))] or sel
    return {"ingredients": sel[:8], "evidence": _search(f"{ingredient or ''} {application or ''} soy ingredient production functionality",
                                                       ["food_innovation", "protein_science", "food_processing"], k=4),
            "pricing_note": "No verified commercial prices are stored for processed ingredients; obtain supplier quotes and use soybean_cost_calculator."}


def t_food_product_developer(idea: str, target_customer: str | None = None, constraints: str | None = None,
                             formulation: list[dict] | None = None, final_moisture_pct: float | None = None) -> dict:
    out = {
        "idea": idea,
        "evaluation_dimensions": ["scientific feasibility", "ingredient suitability", "protein potential", "nutritional value",
                                  "taste feasibility", "texture feasibility", "manufacturing feasibility", "equipment",
                                  "ingredient sourcing", "raw material cost", "production economics", "food safety",
                                  "shelf life", "packaging", "Indian consumer acceptance", "competitors", "differentiation",
                                  "regulatory (FSSAI)"],
        "concepts_and_rd_plan": _search(f"{idea} product concept formulation process R&D plan", ["food_innovation"], k=4),
        "science": _search(f"{idea} soy protein texture flavour beany processing", ["protein_science", "flavour_science", "food_processing"], k=5),
        "papers": _search(f"{idea} soy", ["food_innovation", "food_processing"], k=4, min_year=2010),
        "soybean_raw_material_price": latest_soy_price(),
        "rules": "Formulations are experimental starting points, not validated recipes. Flag allergens (soy), ANFs, microbial risks; cite FSSAI regs generally and advise verification of current text.",
    }
    if formulation:
        out["nutrition_estimate"] = formulation_nutrition(formulation, final_moisture_pct)
    return out


def t_processing_advisor(goal: str, product: str | None = None) -> dict:
    q = f"{goal} {product or ''}"
    return {"processing": _search(q, ["food_processing"], k=5), "flavour_and_protein": _search(q, ["flavour_science", "protein_science"], k=4)}


def t_cost_calculator(formulation: list[dict], batch_kg: float = 100.0, process_yield_pct: float = 90.0,
                      packaging_cost_per_unit: float = 0.0, unit_size_g: float = 100.0,
                      conversion_cost_per_kg: float = 0.0, overhead_pct: float = 0.0, target_margin_pct: float | None = None) -> dict:
    """formulation: [{ingredient, pct, price_inr_per_kg?}] — prices MUST be user-provided except soybean,
    which defaults to the latest exact Indore quote in the dataset."""
    soy = latest_soy_price()
    lines, assumptions, missing = [], [], []
    tot_pct = sum(float(i["pct"]) for i in formulation) or 1
    raw_cost = 0.0
    for it in formulation:
        price = it.get("price_inr_per_kg")
        name = it["ingredient"]
        if price is None and lookup(name)[0] == "whole soybean":
            price = soy["inr_per_kg"]
            assumptions.append(f"{name}: ₹{price}/kg = Indore plant price {soy['date']} (exact, historical — add freight, cleaning & grading loss)")
        if price is None:
            missing.append(name); continue
        kg = batch_kg * float(it["pct"]) / tot_pct
        cost = kg * float(price)
        raw_cost += cost
        lines.append(dict(ingredient=name, pct=round(float(it["pct"]) / tot_pct * 100, 2), kg=round(kg, 3),
                          price_inr_per_kg=float(price), cost_inr=round(cost, 2)))
    out_kg = batch_kg * process_yield_pct / 100
    units = out_kg * 1000 / unit_size_g if unit_size_g else 0
    conv = conversion_cost_per_kg * out_kg
    sub = raw_cost + conv + packaging_cost_per_unit * units
    total = sub * (1 + overhead_pct / 100)
    res = dict(lines=lines, batch_kg=batch_kg, process_yield_pct=process_yield_pct, finished_output_kg=round(out_kg, 2),
               units=round(units), raw_material_cost_inr=round(raw_cost, 2), conversion_cost_inr=round(conv, 2),
               packaging_cost_inr=round(packaging_cost_per_unit * units, 2), overhead_pct=overhead_pct,
               total_cost_inr=round(total, 2),
               cost_per_kg_finished=round(total / out_kg, 2) if out_kg else None,
               cost_per_unit=round(total / units, 2) if units else None,
               assumptions=assumptions + [f"process yield {process_yield_pct}%", f"conversion ₹{conversion_cost_per_kg}/kg finished",
                                          f"packaging ₹{packaging_cost_per_unit}/unit of {unit_size_g} g", f"overhead {overhead_pct}%"],
               missing_prices=missing,
               warning=("Prices missing for: " + ", ".join(missing) + ". Provide supplier quotes — the calculator never invents prices.") if missing else None)
    if target_margin_pct and res["cost_per_unit"]:
        res["price_at_target_margin_ex_gst"] = round(res["cost_per_unit"] / (1 - target_margin_pct / 100), 2)
    return res


def t_research_citations(topic: str, min_year: int | None = None, k: int = 8) -> dict:
    r = retriever()
    if r is None:
        return {"error": _retriever_error}
    hits = r.search(topic, k=k * 2, min_year=min_year)
    papers = [h for h in hits if h["citation"].get("type", "").startswith("peer-reviewed")][:k]
    return {"papers": [dict(ref=i + 1, **{kk: h["citation"].get(kk) for kk in ("label", "url", "year", "doi", "verified")},
                            snippet=h["text"][:400], quality_tier=h["quality_tier"]) for i, h in enumerate(papers)],
            "note": "All papers come from the OpenAlex-derived source registry; 'verified' = Crossref DOI/title check result."}


def t_market_explainer(topic: str) -> dict:
    return {"knowledge": _search(topic, ["indian_agri_markets", "commodity_economics"], k=6),
            "dataset_facts": {k: _eda().get(k) for k in ("period", "annualised_vol_pct", "change_points", "latest_snapshot")}}


# ------------------------------------------------------------------ schemas
FORM_ITEM = {"type": "object", "properties": {"ingredient": {"type": "string"}, "pct": {"type": "number"},
                                               "price_inr_per_kg": {"type": "number"}}, "required": ["ingredient", "pct"]}
COLL = ["biology", "biochemistry", "protein_science", "nutrition", "flavour_science", "food_processing",
        "food_innovation", "indian_agri_markets", "commodity_economics", "price_modelling"]

TOOLS = [
    {"name": "soybean_scientific_research", "description": "Hybrid (semantic+keyword, reranked) search of the Kaikau SOYA soybean knowledge base: curated syntheses, 4,000+ real paper abstracts (OpenAlex), market reports and model docs. Use for any scientific/technical question. Returns passages with citation metadata.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}, "collections": {"type": "array", "items": {"type": "string", "enum": COLL}}, "k": {"type": "integer"}}, "required": ["query"]},
     "fn": t_scientific_research},
    {"name": "soybean_price_forecast", "description": "Run the trained, walk-forward-validated forecasting engine for Indore soybean plant-delivery price (INR/qtl). Returns last observation date, point forecasts at 1/7/15/30 days, 80%/95% intervals, the daily path, SHAP drivers and disclosures. Only Indore has a dense series; other mandis get an indicative spread-adjusted level.",
     "input_schema": {"type": "object", "properties": {"horizon_days": {"type": "integer", "enum": [1, 7, 15, 30]}, "market": {"type": "string"}}, "required": ["horizon_days"]},
     "fn": t_price_forecast},
    {"name": "mandi_market_analysis", "description": "Historical analysis of the uploaded mandi data: latest exact snapshot for 12 centres (Indore, Nagpur, Latur, Akola, Kota, Bundi, Baran, Bhawani Mandi/Jhalawar; plant & mandi), seasonality, volatility, structural breaks, inter-mandi spreads.",
     "input_schema": {"type": "object", "properties": {"focus": {"type": "string", "enum": ["overview", "seasonality", "volatility", "trend", "mandi_comparison", "best_mandi"]}, "centre": {"type": "string"}}, "required": ["focus"]},
     "fn": t_mandi_market_analysis},
    {"name": "soybean_nutrition_analyzer", "description": "Nutrition/protein composition by product form (raw seed, roasted, flours, SPC, SPI, TVP, soymilk, tofu) with moisture basis and sources; optionally estimates nutrition of a formulation (ingredient %).",
     "input_schema": {"type": "object", "properties": {"product_form": {"type": "string"}, "question": {"type": "string"}, "formulation": {"type": "array", "items": FORM_ITEM}, "final_moisture_pct": {"type": "number"}}, "required": ["product_form"]},
     "fn": t_nutrition_analyzer},
    {"name": "soybean_ingredient_explorer", "description": "Soy ingredient database (flours, SPC, SPI, TVP, oil, lecithin, soymilk, tofu, tempeh, natto, hydrolysates, okara, hulls, meal, germ...) with production, composition, functionality, applications, limitations.",
     "input_schema": {"type": "object", "properties": {"ingredient": {"type": "string"}, "application": {"type": "string"}}},
     "fn": t_ingredient_explorer},
    {"name": "soybean_food_product_developer", "description": "Food-innovation workbench: retrieves concept templates, science and papers for a product idea, current soybean raw-material price, and (if a formulation is given) a nutrition estimate. Use for new product ideas, formulations, R&D plans.",
     "input_schema": {"type": "object", "properties": {"idea": {"type": "string"}, "target_customer": {"type": "string"}, "constraints": {"type": "string"}, "formulation": {"type": "array", "items": FORM_ITEM}, "final_moisture_pct": {"type": "number"}}, "required": ["idea"]},
     "fn": t_food_product_developer},
    {"name": "soybean_processing_advisor", "description": "Processing & manufacturing knowledge: extraction, extrusion, dehulling, blanching, fermentation, spray drying, de-flavouring, parameters, QC and food safety.",
     "input_schema": {"type": "object", "properties": {"goal": {"type": "string"}, "product": {"type": "string"}}, "required": ["goal"]},
     "fn": t_processing_advisor},
    {"name": "soybean_cost_calculator", "description": "Transparent manufacturing cost model. Ingredient prices must come from the user (or verified data); soybean defaults to the latest exact Indore quote. Never invents prices; reports missing ones.",
     "input_schema": {"type": "object", "properties": {"formulation": {"type": "array", "items": FORM_ITEM}, "batch_kg": {"type": "number"}, "process_yield_pct": {"type": "number"}, "packaging_cost_per_unit": {"type": "number"}, "unit_size_g": {"type": "number"}, "conversion_cost_per_kg": {"type": "number"}, "overhead_pct": {"type": "number"}, "target_margin_pct": {"type": "number"}}, "required": ["formulation"]},
     "fn": t_cost_calculator},
    {"name": "soybean_research_citations", "description": "Retrieve real scientific papers (title, authors, year, venue, DOI, Crossref verification status) on a topic from the source registry.",
     "input_schema": {"type": "object", "properties": {"topic": {"type": "string"}, "min_year": {"type": "integer"}, "k": {"type": "integer"}}, "required": ["topic"]},
     "fn": t_research_citations},
    {"name": "soybean_market_explainer", "description": "Explain drivers of Indian soybean prices (MSP, arrivals, crush margin, soymeal exports, edible oil, CBOT, imports, monsoon) using market knowledge + dataset facts.",
     "input_schema": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
     "fn": t_market_explainer},
]
TOOL_FNS = {t["name"]: t["fn"] for t in TOOLS}


def api_tools() -> list[dict]:
    return [{k: v for k, v in t.items() if k != "fn"} for t in TOOLS]


def run_tool(name: str, args: dict) -> dict:
    fn = TOOL_FNS.get(name)
    if fn is None:
        return {"error": f"unknown tool {name}"}
    try:
        return fn(**(args or {}))
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
