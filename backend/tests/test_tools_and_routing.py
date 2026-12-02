"""Agent routing, tool registry, nutrition maths, cost calculator, citations."""
import pytest

from app.agents import router
from app.agents.agent import _renumber
from app.tools.composition import formulation_nutrition, lookup
from app.tools.registry import TOOLS, api_tools, run_tool
from rag.citations.citations import format_citation


def test_ten_tools_with_schemas():
    names = {t["name"] for t in TOOLS}
    assert len(names) == 10
    for t in api_tools():
        assert t["input_schema"]["type"] == "object" and t["description"]


@pytest.mark.parametrize("q,intent", [
    ("Forecast soybean prices for the next 15 days", "price_forecast"),
    ("Analyse Indian soybean mandi price trends", "mandi_market"),
    ("Explain soybean protein at a molecular level", "science"),
    ("Help me develop a high-protein soybean snack", "product_dev"),
    ("What is the PDCAAS of soy protein isolate?", "nutrition"),
    ("How do I reduce beany flavour in soymilk?", "processing"),
    ("Give me papers on glycinin gelation", "citations"),
    ("Why did soybean prices rise — is it the soymeal export demand?", "market_drivers"),
    ("Which ingredients can be extracted from soybean?", "ingredient"),
])
def test_intent_detection(q, intent):
    assert intent in router.detect_intents(q)


def test_innovation_mode_and_horizon():
    assert router.innovation_mode("Help me develop a high-protein soybean snack")
    assert not router.innovation_mode("What is glycinin?")
    assert router.horizon_from("next 2 weeks") == 15
    assert router.horizon_from("tomorrow's price") in (1, 7, 15, 30)
    assert router.horizon_from("next month") == 30
    assert router.market_from("price in Latur mandi") == "Latur"


def test_offline_plan_caps_tools():
    calls = router.plan("Develop a soy snack, forecast prices, cost and nutrition, with papers")
    assert 1 <= len(calls) <= 4


def test_composition_lookup_and_bases():
    k, comp = lookup("soy protein isolate")
    assert k and comp[1] > 80   # SPI protein ≥ ~85 g/100 g as-is
    out = run_tool("soybean_nutrition_analyzer", {"product_form": "whole soybean"})
    c = out["composition_per_100g_as_is"]
    assert c["protein_dry_basis"] > c["protein"], "dry-basis protein must exceed as-is"


def test_formulation_high_protein_claim():
    r = formulation_nutrition([{"ingredient": "soy protein isolate", "pct": 40}, {"ingredient": "rice flour", "pct": 60}])
    p = r["per_100g"]
    assert p["protein_energy_pct"] > 20 and p["fssai_high_protein_claim_likely"]
    assert 35 < p["protein"] < 42   # 0.4×~88 g + 0.6×~6 g


def test_cost_calculator_never_invents_prices():
    out = run_tool("soybean_cost_calculator", {"formulation": [{"ingredient": "whole soybean", "pct": 70},
                                                              {"ingredient": "mystery spice", "pct": 30}]})
    text = str(out).lower()
    assert "mystery spice" in text and ("missing" in text or "provide" in text)


def test_unknown_tool_and_bad_args():
    assert "error" in run_tool("does_not_exist", {})
    assert "error" in run_tool("soybean_cost_calculator", {"bogus": 1})


def test_citation_formatting():
    c = format_citation({"kind": "paper", "authors": "Schmutz J et al.", "year": 2010, "title": "Genome sequence of the palaeopolyploid soybean",
                         "venue": "Nature", "doi": "10.1038/nature08670", "source_db": "Europe PMC"})
    assert c["url"] == "https://doi.org/10.1038/nature08670" and "Europe PMC" in c["type"]
    r = format_citation({"kind": "report", "report_month": "2026-11", "page": 3})
    assert "licensed" in r["label"]


def test_renumber_citations():
    all_c = ["a", "b", "x", "y"]
    assert _renumber("foo [1] bar [2]", all_c, ["x", "y"]) == "foo [3] bar [4]"
