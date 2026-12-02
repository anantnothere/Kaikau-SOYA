"""Forecast horizons, model loading, interval sanity, mandi filtering."""
import json

import pandas as pd
import pytest

from app.core.paths import FORECAST_MODELS, REPORTS
from app.tools.registry import run_tool
from ml.forecasting.forecaster import forecast


@pytest.fixture(scope="module")
def fc15():
    return forecast(15)


def test_model_artifacts_exist():
    latest = json.loads((FORECAST_MODELS / "latest.json").read_text())
    vdir = FORECAST_MODELS / latest["version"]
    cfg = json.loads((vdir / "config.json").read_text())
    assert set(cfg["chosen"]) == {"1d", "7d", "15d", "30d"}
    assert (vdir / "feature_schema.json").exists() and (vdir / "metrics.csv").exists()


@pytest.mark.parametrize("h", [1, 7, 15, 30])
def test_horizons(h):
    f = forecast(h)
    assert f["horizon_days"] == h
    assert f["path"], "empty forecast path"
    assert f["last_observation"]["date"] == "2026-10-31"


def test_intervals_ordered_and_widen(fc15):
    a = fc15["anchors"]
    for v in a.values():
        assert v["lo95"] <= v["lo80"] <= v["point"] <= v["hi80"] <= v["hi95"]
    w = [a[k]["hi80"] - a[k]["lo80"] for k in ("1d", "7d", "15d", "30d")]
    assert w == sorted(w), "interval width should grow with horizon"


def test_disclosures_present(fc15):
    text = " ".join(fc15["disclosures"]).lower()
    assert "not a live price" in text and "interval" in text


def test_selected_models_never_worse_than_naive():
    cmp = pd.read_csv(REPORTS / "model_evaluation" / "model_comparison.csv")
    cfg = json.loads((FORECAST_MODELS / json.loads((FORECAST_MODELS / "latest.json").read_text())["version"] / "config.json").read_text())
    for h, c in cfg["chosen"].items():
        naive = cmp[(cmp.horizon == h) & (cmp.model == "Naive")].MAE.iloc[0]
        assert c["MAE"] <= naive + 1e-6


def test_non_indore_market_is_flagged():
    out = run_tool("soybean_price_forecast", {"horizon_days": 7, "market": "Latur"})
    assert "market_note" in out and "Indore" in out["market_note"]


def test_mandi_analysis_filters_centre():
    out = run_tool("mandi_market_analysis", {"focus": "overview", "centre": "Kota"})
    assert "error" not in out
    assert out["latest_snapshot_date"] <= "2026-10-31"
    hist = out["centre_history"]
    assert hist and all(r["price_inr_qtl"] > 0 for r in hist)
    assert "NOT statistically supported" in run_tool("mandi_market_analysis", {"focus": "best_mandi"})["best_mandi_caveat"]
