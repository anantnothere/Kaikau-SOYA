"""Ingest AGMARKNET / eNAM mandi price exports (CSV or XLSX) for soybean.

Kaikau SOYA ships without AGMARKNET data (only the user's Agriwatch reports were supplied).
Download "Price" reports for commodity *Soyabean* from https://agmarknet.gov.in (or data.gov.in
"Variety-wise Daily Market Prices") and drop the files into data/external/agmarknet/, then run:

    python -m ml.ingestion.agmarknet_csv

Output: data/processed/agmarknet_soybean.csv with columns
    date, state, district, market, variety, min_price, max_price, modal_price, arrivals_tonnes
(prices INR/quintal). Rows are validated (min ≤ modal ≤ max, plausible range) and de-duplicated.
With this file, mandi-level models become possible; the current forecaster uses Indore only.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from app.core.paths import EXTERNAL, PROCESSED

SRC = EXTERNAL / "agmarknet"
ALIASES = {
    "date": ["arrival_date", "price date", "reported date", "date"],
    "state": ["state", "state name"],
    "district": ["district", "district name"],
    "market": ["market", "market name", "apmc"],
    "commodity": ["commodity"],
    "variety": ["variety"],
    "min_price": ["min_price", "min price (rs./quintal)", "min price", "minimum price"],
    "max_price": ["max_price", "max price (rs./quintal)", "max price", "maximum price"],
    "modal_price": ["modal_price", "modal price (rs./quintal)", "modal price"],
    "arrivals_tonnes": ["arrivals (tonnes)", "arrivals", "arrival"],
}


def _norm(c: str) -> str:
    return re.sub(r"\s+", " ", str(c).strip().lower())


def standardise(df: pd.DataFrame) -> pd.DataFrame:
    cols = {_norm(c): c for c in df.columns}
    out = pd.DataFrame()
    for k, names in ALIASES.items():
        for n in names:
            if n in cols:
                out[k] = df[cols[n]]
                break
    missing = {"date", "market", "modal_price"} - set(out.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}; got {list(df.columns)}")
    if "commodity" in out:
        out = out[out["commodity"].astype(str).str.contains("soya|soybean", case=False, na=False)]
    out["date"] = pd.to_datetime(out["date"], dayfirst=True, errors="coerce")
    for c in ("min_price", "max_price", "modal_price", "arrivals_tonnes"):
        if c in out:
            out[c] = pd.to_numeric(out[c].astype(str).str.replace(",", ""), errors="coerce")
    out = out.dropna(subset=["date", "modal_price"])
    ok = out["modal_price"].between(1500, 15000)
    if {"min_price", "max_price"} <= set(out.columns):
        ok &= (out["min_price"] <= out["modal_price"] + 1) & (out["modal_price"] <= out["max_price"] + 1)
    out = out[ok].drop(columns=["commodity"], errors="ignore")
    return out.drop_duplicates(["date", "market", "variety"] if "variety" in out else ["date", "market"]).sort_values(["market", "date"])


def load_dir(src: Path = SRC) -> pd.DataFrame:
    frames = []
    for p in sorted(src.glob("*")):
        if p.suffix.lower() == ".csv":
            frames.append(standardise(pd.read_csv(p)))
        elif p.suffix.lower() in (".xlsx", ".xls"):
            frames.append(standardise(pd.read_excel(p)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    SRC.mkdir(parents=True, exist_ok=True)
    df = load_dir()
    if df.empty:
        print(f"No AGMARKNET files found in {SRC}. See module docstring for how to obtain them.")
        return
    df.to_csv(PROCESSED / "agmarknet_soybean.csv", index=False)
    print(f"{len(df)} rows, {df.market.nunique()} markets, {df.date.min().date()} → {df.date.max().date()}")


if __name__ == "__main__":
    main()
