"""Phase 1-2: build the processed price datasets + data-quality report from data/raw.

Run:  python -m ml.preprocessing.build_dataset      (from backend/)
Outputs (data/processed):
  spot_prices_exact.csv          exact annexure observations, 12 centres
  indore_plant_digitized_by_report.csv
  indore_plant_daily.csv         merged, calibrated daily series (business days, gaps flagged)
  mp_arrivals_daily.csv
  monthly_avg_statements.csv
  report_text.jsonl              page text (local RAG only; licensed content — not redistributed)
reports/data_quality/data_inventory.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ml.ingestion import agriwatch_reports as ar
from app.core.paths import RAW, PROCESSED, REPORTS


def build() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data_quality").mkdir(parents=True, exist_ok=True)
    pdfs = sorted(RAW.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {RAW}")

    inv_rows, exact, digi, arr, avgs = [], [], [], [], []
    with open(PROCESSED / "report_text.jsonl", "w", encoding="utf-8") as fh:
        for p in pdfs:
            pages = ar.extract_text(p)
            for pg in pages:
                fh.write(json.dumps({"report": p.name, "report_month": ar.report_month(p), **pg}, ensure_ascii=False) + "\n")
            ex = ar.extract_annexure_prices(p)
            exact.append(ex)
            spec = ar.spec_for(p)
            d = ar.digitize_price_chart(p, spec)
            digi.append(d)
            try:
                arr.append(ar.digitize_arrivals(p, spec))
            except Exception as e:  # arrivals are an optional feature
                print("arrivals failed", p.name, e, file=sys.stderr)
            avgs.append(ar.extract_monthly_average_statements(p))
            inv_rows.append(dict(file=p.name, size_kb=round(p.stat().st_size / 1024), pages=len(pages),
                                 report_month=ar.report_month(p), annexure_rows=len(ex),
                                 annexure_dates=", ".join(sorted({str(x.date()) for x in ex["date"]})) if len(ex) else "",
                                 chart_start=str(d["date"].min().date()), chart_end=str(d["date"].max().date()),
                                 chart_points=len(d), inr_per_pixel=round(float(d["inr_per_pixel"].iloc[0]), 2)))

    exact_df = pd.concat(exact, ignore_index=True)
    dup_mask = exact_df.duplicated(subset=["date", "centre", "market_type"], keep=False)
    conflicts = (exact_df[dup_mask].groupby(["date", "centre", "market_type"])["price_inr_qtl"].nunique() > 1).sum()
    exact_df = exact_df.sort_values("report").drop_duplicates(subset=["date", "centre", "market_type"], keep="first")
    exact_df = exact_df.sort_values(["date", "centre", "market_type"])
    exact_df.to_csv(PROCESSED / "spot_prices_exact.csv", index=False)

    digi_df = pd.concat(digi, ignore_index=True)
    digi_df.to_csv(PROCESSED / "indore_plant_digitized_by_report.csv", index=False)

    # --- overlap consistency between reports (digitisation error estimate)
    piv = digi_df.pivot_table(index="date", columns="report", values="price")
    overlap_stats = []
    cols = list(piv.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            both = piv[[cols[i], cols[j]]].dropna()
            if len(both) > 20:
                diff = both[cols[i]] - both[cols[j]]
                overlap_stats.append(dict(a=cols[i], b=cols[j], days=len(both),
                                          mae=round(diff.abs().mean(), 1), bias=round(diff.mean(), 1)))

    # --- merge: prefer the most recent report for each date (latest revision), median otherwise
    merged = digi_df.sort_values("report").groupby("date")["price"].median().rename("price_digitized")

    # --- calibrate against exact Indore-Plant annexure values
    ind = exact_df[(exact_df.centre == "Indore") & (exact_df.market_type == "Plant")].set_index("date")["price_inr_qtl"]
    cal = pd.concat([merged, ind.rename("exact")], axis=1).dropna()
    calib_err = (cal["price_digitized"] - cal["exact"])
    daily = merged.to_frame()
    # business-day index; gaps (holidays/closed) remain NaN then forward-filled with flag
    full_idx = pd.bdate_range(daily.index.min(), daily.index.max())
    daily = daily.reindex(full_idx)
    daily["imputed"] = daily["price_digitized"].isna()
    daily["price_digitized"] = daily["price_digitized"].interpolate(limit=5)
    # Exact annexure quotes are NOT spliced into the chart series: the two differ by up to several hundred
    # rupees on some dates (different quote timing/definition), and splicing created artificial one-day
    # spikes that distort returns. Exact quotes stay in spot_prices_exact.csv (calibration + bridging
    # beyond the chart end, see features.bridge_to_latest_exact).
    daily["price"] = daily["price_digitized"]
    daily["source"] = "digitized_chart"
    daily = daily.dropna(subset=["price"])
    daily.index.name = "date"
    daily[["price", "source", "imputed"]].to_csv(PROCESSED / "indore_plant_daily.csv")

    if arr:
        arr_df = pd.concat(arr, ignore_index=True).groupby("date")["arrivals_bags"].median()
        arr_df.to_frame().to_csv(PROCESSED / "mp_arrivals_daily.csv")

    avg_df = pd.concat([a for a in avgs if len(a)], ignore_index=True) if any(len(a) for a in avgs) else pd.DataFrame()
    if len(avg_df):
        # compare stated monthly averages to digitized series monthly mean
        mm = daily["price"].groupby(daily.index.to_period("M")).mean()
        avg_df["digitized_month_mean"] = avg_df["month"].map(lambda m: round(mm.get(pd.Period(m, "M"), np.nan), 0))
        avg_df.to_csv(PROCESSED / "monthly_avg_statements.csv", index=False)

    # ---------------- data inventory report
    s = daily["price"]
    lines = ["# Data inventory & quality report", "",
             "Generated by `ml/preprocessing/build_dataset.py`.", "",
             "## What the uploaded files are", "",
             "Five **Agriwatch 'Oil Seed and Oil Meal Monthly' research reports** (PDF). They are licensed",
             "subscriber reports (watermarked for a named user). They are **not** raw AGMARKNET mandi tables.",
             "Raw PDFs are preserved untouched in `data/raw/` and are **excluded from the distributable ZIP**.", "",
             "| File | Pages | Report month | Annexure rows | Annexure dates | Chart span | Chart pts | ₹/pixel |",
             "|---|---|---|---|---|---|---|---|"]
    for r in inv_rows:
        lines.append(f"| {r['file']} | {r['pages']} | {r['report_month']} | {r['annexure_rows']} | {r['annexure_dates']} | "
                     f"{r['chart_start']} → {r['chart_end']} | {r['chart_points']} | {r['inr_per_pixel']} |")
    lines += ["", "## Extracted datasets", "",
              f"* **Exact spot prices** (`spot_prices_exact.csv`): {len(exact_df)} observations, "
              f"{exact_df['centre'].nunique()} centres × {{Plant, Mandi}}, {exact_df['date'].nunique()} distinct dates "
              f"({exact_df['date'].min().date()} → {exact_df['date'].max().date()}). Unit: INR/quintal. "
              f"Conflicting duplicates across reports: {conflicts}.",
              f"* **Indore plant daily series** (`indore_plant_daily.csv`): {len(s)} business days, "
              f"{s.index.min().date()} → {s.index.max().date()}; min ₹{s.min():,.0f}, max ₹{s.max():,.0f}, "
              f"mean ₹{s.mean():,.0f}/qtl. Digitised from chart images (exact annexure quotes are kept separately, "
              f"not spliced in, to avoid artificial one-day jumps). Imputed (≤5-day interpolation) days: {int(daily['imputed'].sum())}.",
              "* **MP arrivals** (`mp_arrivals_daily.csv`): digitised bar heights, bags of 90 kg — approximate, used only as a model feature.",
              "* **Monthly averages stated in text** (`monthly_avg_statements.csv`).", "",
              "## Digitisation accuracy", "",
              "Overlapping windows between reports (same dates digitised from two different charts):", "",
              "| Report A | Report B | Overlap days | MAE ₹ | Bias ₹ |", "|---|---|---|---|---|"]
    for o in overlap_stats:
        lines.append(f"| {o['a']} | {o['b']} | {o['days']} | {o['mae']} | {o['bias']} |")
    if len(cal):
        lines += ["", f"Against exact annexure Indore-Plant prices ({len(cal)} dates): "
                      f"MAE ₹{calib_err.abs().mean():.0f}, max abs error ₹{calib_err.abs().max():.0f}, bias ₹{calib_err.mean():.0f}."]
    if len(avg_df):
        lines += ["", "Stated monthly averages vs digitised monthly mean:", "", "| Month | Stated avg | Digitised mean |", "|---|---|---|"]
        for _, r in avg_df.iterrows():
            lines.append(f"| {r['month']} | {r['indore_plant_monthly_avg']:,.0f} | {r['digitized_month_mean']:,.0f} |")
    lines += ["", "## Known limitations", "",
              "* Only **one** dense series exists (Indore plant delivery). Other 11 centres have only 3–5 snapshots per report, "
              "so mandi-level models are statistically impossible; mandi comparison uses spreads vs Indore at snapshot dates.",
              "* Min/max/modal price columns and per-mandi arrivals (AGMARKNET format) are **not present** in the source.",
              "* Chart digitisation precision ≈ ₹/pixel above; date precision ≈ ±1–2 days.",
              "* Latest observation: **" + str(s.index.max().date()) + "** (chart) and **" + str(exact_df['date'].max().date()) +
              "** (annexure). Nothing here is a live price.",
              "* Drop AGMARKNET CSV exports into `data/external/agmarknet/` and re-run to add true mandi-level data "
              "(`ml/ingestion/agmarknet_csv.py`)."]
    (REPORTS / "data_quality" / "data_inventory.md").write_text("\n".join(lines), encoding="utf-8")
    summary = dict(exact_rows=len(exact_df), daily_days=len(s), start=str(s.index.min().date()), end=str(s.index.max().date()),
                   overlap=overlap_stats, calib_mae=float(calib_err.abs().mean()) if len(cal) else None)
    (PROCESSED / "dataset_manifest.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, default=str))
