"""Deterministic intent router.

Used (a) to decide whether Food-Innovation mode is active, (b) as the complete tool plan in
offline mode (no LLM key), and (c) in tests to check routing. With an LLM available, Claude
chooses tools itself; this router only sets the mode.
"""
from __future__ import annotations

import re

INTENTS = {
    "price_forecast": r"forecast|predict|next \d+ ?days?|expected price|will .*price|price (?:outlook|tomorrow|next)|coming (?:week|month|days)|future price",
    "mandi_market": r"mandi|market situation|price trend|seasonal|seasonality|arrivals?|historical price|which market|best price|spread|volatil|indore|latur|kota|nagpur|akola|bundi|baran|jhalawar|\be-?nam\b|apmc|states? (?:produce|grow)|production in india|acreage|sowing area",
    "market_drivers": r"drive|driver|why .*price|factors?|msp|crush|soymeal|soy ?meal|export|import|palm oil|cbot|monsoon|demand|supply|balance sheet",
    "nutrition": r"nutri|calorie|kcal|vitamin|mineral|iron|calcium|amino|diaas|pdcaas|digestib|protein content|omega|fibre|fiber|antinutri|phytate|isoflavone health|how much protein|protein (?:in|per) \d|cholesterol|\bldl\b|health|safe (?:for|to eat)|\bsafe\b.*\b(?:men|women|children|eat)|muscle|dry basis|as-is basis|malnutrition|diet",
    "ingredient": r"ingredient|isolate|concentrate|\bspi\b|\bspc\b|\btvp\b|lecithin|okara|tofu|tempeh|natto|soy ?milk|soy flour|hydrolys|derivative|extract(?:ed)? from|textured soy|uses of",
    "product_dev": r"develop|launch|new product|formulat|recipe|snack|bar\b|nugget|crisps?|chips|beverage|biscuit|cookie|meat analog|plant-based|product idea|innovation|prototype|manufactur|consumer|acceptance|hybrid meat|market fit|launch",
    "processing": r"process|extrusion|extrude|dehull|blanch|roast|ferment|spray dry|extract protein|extraction|precipitat|beany|flavou?r|taste|texture|shelf[- ]life|packag|food safety|bitter|coagul|spray[- ]?dr|ultrasound|high pressure|is .* made|how .* made|manufacturing process|aflatoxin|contamina",
    "cost": r"cost|price per|margin|economics|budget|₹|rupee|inr per|raw material cost",
    "citations": r"papers?|citations?|references?|studies|literature|journal|doi",
    "science": r"glycinin|conglycinin|genome|gene|chromosom|nodul|rhizobium|photosynth|biochem|molecul|structure|enzyme|lipoxygenase|trypsin|chemistry|biology|disease|pest|breeding|seed development|growth stage",
}

TOOL_FOR = {
    "price_forecast": "soybean_price_forecast", "mandi_market": "mandi_market_analysis", "market_drivers": "soybean_market_explainer",
    "nutrition": "soybean_nutrition_analyzer", "ingredient": "soybean_ingredient_explorer", "product_dev": "soybean_food_product_developer",
    "processing": "soybean_processing_advisor", "cost": "soybean_cost_calculator", "citations": "soybean_research_citations",
    "science": "soybean_scientific_research",
}


def detect_intents(q: str) -> list[str]:
    ql = q.lower()
    hits = [k for k, pat in INTENTS.items() if re.search(pat, ql)]
    # disambiguation
    if "price_forecast" in hits and "cost" in hits and not re.search(r"cost of|manufactur|formulat|per unit", ql):
        hits.remove("cost")
    if "product_dev" in hits and "price_forecast" in hits and not re.search(r"snack|product|formulat", ql):
        hits.remove("product_dev")
    return hits or ["science"]


def innovation_mode(q: str) -> bool:
    return "product_dev" in detect_intents(q)


def horizon_from(q: str) -> int:
    m = re.search(r"(\d+)\s*(?:-|to)?\s*(day|days|d\b|week|weeks|month)", q.lower())
    if not m:
        return 15 if "fortnight" in q.lower() else (7 if "week" in q.lower() else (30 if "month" in q.lower() else 15))
    n = int(m.group(1)); unit = m.group(2)
    days = n * 7 if unit.startswith("week") else (n * 30 if unit.startswith("month") else n)
    return min([1, 7, 15, 30], key=lambda h: abs(h - days))


def market_from(q: str) -> str:
    for m in ["indore", "latur", "kota", "nagpur", "akola", "bundi", "baran", "jhalawar", "bhawani"]:
        if m in q.lower():
            return m.title()
    return "Indore"


def plan(q: str) -> list[tuple[str, dict]]:
    """Tool plan for offline mode."""
    calls = []
    for intent in detect_intents(q):
        t = TOOL_FOR[intent]
        if t == "soybean_price_forecast":
            calls.append((t, {"horizon_days": horizon_from(q), "market": market_from(q)}))
        elif t == "mandi_market_analysis":
            focus = "seasonality" if "season" in q.lower() else ("best_mandi" if re.search(r"best|better|which mandi|compare", q.lower()) else "overview")
            calls.append((t, {"focus": focus}))
        elif t == "soybean_nutrition_analyzer":
            calls.append((t, {"product_form": q, "question": q}))
        elif t == "soybean_ingredient_explorer":
            m = re.search(r"isolate|concentrate|tvp|lecithin|okara|tofu|tempeh|natto|soy ?milk|flour|hydrolys|oil|meal|hull|germ", q.lower())
            calls.append((t, {"ingredient": m.group(0) if m else None}))
        elif t == "soybean_food_product_developer":
            calls.append((t, {"idea": q}))
        elif t == "soybean_processing_advisor":
            calls.append((t, {"goal": q}))
        elif t == "soybean_cost_calculator":
            continue  # needs structured inputs; handled by LLM or explicit API
        elif t == "soybean_research_citations":
            calls.append((t, {"topic": q}))
        elif t == "soybean_market_explainer":
            calls.append((t, {"topic": q}))
        else:
            calls.append((t, {"query": q}))
    if not calls:
        calls.append(("soybean_scientific_research", {"query": q}))
    return calls[:4]
