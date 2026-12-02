"""Approximate composition table (per 100 g as-is) used for formulation nutrition estimates.

Provenance: USDA FoodData Central SR Legacy where noted (S19); 'typical' rows are literature
typical values and are flagged as approximate. These are for R&D estimates only — label
values must come from accredited lab analysis.
"""

COMPOSITION = {
    # name: (moisture, protein, fat, carbohydrate, fibre, kcal, source)
    "whole soybean": (8.5, 36.5, 19.9, 30.2, 9.3, 446, "USDA SR Legacy 16108"),
    "roasted soybean": (2.0, 39.6, 21.6, 29.8, 9.0, 471, "approx. from raw seed on 2% moisture basis"),
    "full-fat soy flour": (5.2, 34.5, 20.7, 35.2, 9.6, 436, "USDA SR Legacy 16115 (raw full-fat flour)"),
    "defatted soy flour": (7.3, 51.5, 1.2, 33.9, 17.5, 330, "USDA SR Legacy 16117"),
    "soy protein concentrate": (5.8, 63.6, 0.5, 25.4, 5.5, 331, "USDA SR Legacy 16420 (alcohol extraction)"),
    "soy protein isolate": (5.0, 88.3, 3.4, 7.4, 5.6, 335, "USDA SR Legacy 16122"),
    "soy crisps (60% protein)": (4.0, 60.0, 2.0, 30.0, 2.0, 380, "typical commercial spec (approx.)"),
    "textured soy protein": (8.0, 52.0, 1.0, 33.0, 13.0, 345, "typical spec (approx.)"),
    "soymilk": (88.0, 3.3, 1.8, 6.0, 0.6, 54, "typical unsweetened (approx.)"),
    "tofu (firm)": (75.0, 13.0, 8.0, 3.0, 2.0, 140, "typical (approx.)"),
    "rice flour": (11.9, 6.0, 1.4, 80.1, 2.4, 366, "USDA SR Legacy 20061"),
    "corn starch": (8.3, 0.3, 0.1, 91.3, 0.9, 381, "USDA SR Legacy 20027"),
    "wheat flour (atta)": (11.0, 12.1, 1.7, 71.0, 11.2, 340, "typical whole-wheat atta (approx.; IFCT for India)"),
    "refined wheat flour (maida)": (11.9, 10.3, 1.0, 76.3, 2.7, 364, "USDA SR Legacy 20081"),
    "oats": (8.2, 16.9, 6.9, 66.3, 10.6, 389, "USDA SR Legacy 20038"),
    "sugar": (0.0, 0.0, 0.0, 100.0, 0.0, 387, "USDA sucrose"),
    "jaggery": (7.0, 0.4, 0.1, 88.0, 0.0, 380, "typical (approx.)"),
    "dates": (21.3, 2.5, 0.4, 75.0, 8.0, 282, "USDA SR Legacy 09087"),
    "peanut butter": (1.8, 22.5, 51.4, 22.3, 4.8, 597, "USDA SR Legacy 16098 (approx.)"),
    "peanuts roasted": (1.6, 23.7, 49.7, 21.5, 8.0, 585, "USDA (approx.)"),
    "almonds": (4.4, 21.2, 49.9, 21.6, 12.5, 579, "USDA SR Legacy 12061"),
    "cocoa powder": (3.0, 19.6, 13.7, 57.9, 37.0, 228, "USDA SR Legacy 19165"),
    "skim milk powder": (3.2, 36.2, 0.8, 52.0, 0.0, 362, "USDA SR Legacy 01091"),
    "vegetable oil": (0.0, 0.0, 100.0, 0.0, 0.0, 884, "USDA"),
    "salt": (0.0, 0.0, 0.0, 0.0, 0.0, 0, "—"),
    "spice mix": (8.0, 12.0, 8.0, 50.0, 25.0, 320, "generic masala (approx.)"),
    "water": (100.0, 0.0, 0.0, 0.0, 0.0, 0, "—"),
    "glycerol": (0.0, 0.0, 0.0, 0.0, 0.0, 432, "glycerol (polyol, energy 4.32 kcal/g)"),
    "methylcellulose": (5.0, 0.0, 0.0, 95.0, 95.0, 0, "food hydrocolloid (approx.)"),
    "wheat gluten": (8.2, 75.2, 1.9, 13.8, 0.6, 370, "USDA SR Legacy 20126"),
    "calcium carbonate": (0.0, 0.0, 0.0, 0.0, 0.0, 0, "mineral"),
}

ALIASES = {
    "soybean": "whole soybean", "soya": "whole soybean", "spi": "soy protein isolate", "isolate": "soy protein isolate",
    "spc": "soy protein concentrate", "concentrate": "soy protein concentrate", "tvp": "textured soy protein",
    "soy chunks": "textured soy protein", "soya chunks": "textured soy protein", "defatted flour": "defatted soy flour",
    "soy flour": "full-fat soy flour", "atta": "wheat flour (atta)", "maida": "refined wheat flour (maida)",
    "oil": "vegetable oil", "peanut": "peanuts roasted", "masala": "spice mix", "seasoning": "spice mix",
    "soy crisps": "soy crisps (60% protein)", "starch": "corn starch", "caco3": "calcium carbonate",
}


def lookup(name: str):
    n = name.lower().strip()
    if n in COMPOSITION:
        return n, COMPOSITION[n]
    if n in ALIASES:
        return ALIASES[n], COMPOSITION[ALIASES[n]]
    for k in COMPOSITION:
        if n in k or k in n:
            return k, COMPOSITION[k]
    for a, k in ALIASES.items():
        if a in n:
            return k, COMPOSITION[k]
    return None, None


def formulation_nutrition(items: list[dict], process_moisture_pct: float | None = None) -> dict:
    """items: [{ingredient, pct}] percent by weight of the dry mix / recipe.
    process_moisture_pct: final product moisture after processing (dry basis recalculation)."""
    tot = sum(float(i["pct"]) for i in items) or 1.0
    agg = dict(moisture=0.0, protein=0.0, fat=0.0, carbohydrate=0.0, fibre=0.0, kcal=0.0)
    unknown, used = [], []
    for it in items:
        key, comp = lookup(it["ingredient"])
        w = float(it["pct"]) / tot
        if comp is None:
            unknown.append(it["ingredient"]); continue
        used.append(f"{it['ingredient']} → {key} ({comp[6]})")
        for f, v in zip(["moisture", "protein", "fat", "carbohydrate", "fibre", "kcal"], comp[:6]):
            agg[f] += w * v
    out = {k: round(v, 1) for k, v in agg.items()}
    basis = "per 100 g of formulation as mixed"
    if process_moisture_pct is not None and agg["moisture"] < 100:
        solids = 100 - agg["moisture"]
        f = (100 - process_moisture_pct) / solids
        out = {k: round(v * f, 1) for k, v in agg.items() if k != "moisture"}
        out["moisture"] = process_moisture_pct
        basis = f"per 100 g of finished product at {process_moisture_pct}% moisture (mass-balance estimate)"
    e = out.get("kcal") or 1
    out["protein_energy_pct"] = round(out["protein"] * 4 / e * 100, 1) if e else None
    out["fssai_high_protein_claim_likely"] = bool(out["protein_energy_pct"] and out["protein_energy_pct"] >= 20)
    return dict(per_100g=out, basis=basis, ingredients_matched=used, unknown_ingredients=unknown,
                note="Calculated estimate from typical composition; confirm with NABL lab proximate analysis before labelling.")
