"""Data ingestion, cleaning and feature engineering (incl. leakage checks)."""
import numpy as np
import pandas as pd
import pytest

from app.core.paths import PROCESSED, RAW
from ml.feature_engineering.features import HORIZONS, load_series, make_features, make_targets, msp_for


def test_exact_prices_schema_and_ranges():
    ex = pd.read_csv(PROCESSED / "spot_prices_exact.csv", parse_dates=["date"])
    assert {"date", "centre", "market_type", "price_inr_qtl"} <= set(ex.columns)
    assert len(ex) >= 200
    assert ex.price_inr_qtl.between(2500, 12000).all(), "soybean prices outside plausible ₹/qtl range"
    assert not ex.duplicated(["date", "centre", "market_type"]).any()
    latest = ex[(ex.centre == "Indore") & (ex.market_type == "Plant")].sort_values("date").iloc[-1]
    assert str(latest.date.date()) == "2026-10-31" and latest.price_inr_qtl == 7200


def test_daily_series_clean():
    df = load_series()
    assert df.index.is_monotonic_increasing and not df.index.duplicated().any()
    assert df.price.notna().all()
    assert df.price.between(2500, 12000).all()
    r = np.log(df.price).diff().abs().dropna()
    # the Sept-2021 post-spike collapse (~₹8,300 → ₹6,600 across a weekend) is real; anything larger is an artefact
    assert (r < 0.25).all(), "implausible >25% single-day jump in digitised series"
    assert (r > 0.08).sum() <= 5, "too many large one-day jumps — check splicing/digitisation"
    assert len(df) > 1200


def test_bridge_flags_interpolated_days():
    df = load_series(with_bridge=True)
    assert df.index.max() == pd.Timestamp("2026-10-31")
    assert (df.source == "bridged_interpolation").sum() > 0
    assert df.loc["2026-10-31", "source"] == "annexure_exact"


def test_features_have_no_lookahead():
    df = load_series()
    X = make_features(df)
    cut = df.index[-60]
    df2 = df.copy()
    df2.loc[df2.index > cut, "price"] *= 1.5   # perturb the future
    X2 = make_features(df2)
    a, b = X.loc[:cut].dropna(), X2.loc[:cut].dropna()
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)


def test_targets_are_future_returns():
    df = load_series()
    y = make_targets(df)
    for k, h in HORIZONS.items():
        assert y[k].iloc[-h:].isna().all()
        i = 100
        expect = np.log(df.price.iloc[i + h]) - np.log(df.price.iloc[i])
        assert y[k].iloc[i] == pytest.approx(expect)


def test_msp_lookup():
    assert msp_for(pd.Timestamp("2024-11-15")) == 4892
    assert msp_for(pd.Timestamp("2023-03-01")) == 4300  # 2022-23 marketing year


@pytest.mark.skipif(not any(RAW.glob("*.pdf")) if RAW.exists() else True, reason="licensed PDFs not distributed")
def test_annexure_parser_on_raw_pdf():
    from ml.ingestion.agriwatch_reports import extract_annexure_prices
    pdf = sorted(RAW.glob("*Nov-26*.pdf"))[0]
    d = extract_annexure_prices(pdf)
    assert len(d) >= 10 and (d.centre == "Indore").any()
