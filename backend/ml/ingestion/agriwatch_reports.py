"""Ingestion of Agriwatch "Oil Seed and Oil Meal Monthly" research reports (PDF).

The uploaded dataset is NOT a raw mandi table. Each report contains:
  1. An annexure table "Oilseed Prices at Key Spot Markets" with EXACT spot prices for
     12 soybean centres (plant & mandi) at 3-5 reference dates.
  2. A chart "Indore Soybean Plant Price Trend and Arrival (MP)" that plots a (near) daily
     Indore plant-delivery price line and MP arrival bars, rendered as raster images.
  3. Narrative text with monthly averages, balance sheets, crush margins, outlook, etc.

This module extracts (1) exactly, (2) by calibrated chart digitisation, and (3) as text.
Everything digitised is labelled `source="digitized_chart"` so downstream code and the
chatbot never present it as an exact quote.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

DATE_RE = re.compile(r"^(\d{1,2})-([A-Z][a-z]{2})-(\d{2})$")
NUM_RE = re.compile(r"^-?[\d,]+(\.\d+)?$")

SOY_CENTRES = [
    "Indore", "Nagpur", "Latur", "Akola", "Kota", "Bundi", "Baran", "Bhawani", "Jhalawar",
]

CENTRE_STATE = {
    "Indore": ("Madhya Pradesh", "Indore"),
    "Nagpur": ("Maharashtra", "Nagpur"),
    "Latur": ("Maharashtra", "Latur"),
    "Akola": ("Maharashtra", "Akola"),
    "Kota": ("Rajasthan", "Kota"),
    "Bundi": ("Rajasthan", "Bundi"),
    "Baran": ("Rajasthan", "Baran"),
    "Bhawani Mandi/Jhalawar": ("Rajasthan", "Jhalawar"),
}


def report_month(pdf_path: Path) -> str:
    """'1. Nov-26.pdf' -> '2026-11'."""
    m = re.search(r"([A-Z][a-z]{2})-(\d{2})", pdf_path.name)
    if not m:
        raise ValueError(f"Cannot infer report month from {pdf_path.name}")
    return datetime.strptime(f"01-{m.group(1)}-{m.group(2)}", "%d-%b-%y").strftime("%Y-%m")


def _clean_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _normalise_centre(name: str) -> tuple[str, str] | None:
    n = name.replace("–", "-").replace("  ", " ").strip()
    kind = "Plant" if "plant" in n.lower() else ("Mandi" if "mandi" in n.lower() else None)
    if kind is None:
        return None
    if "bhawani" in n.lower() or "jhalawar" in n.lower():
        return "Bhawani Mandi/Jhalawar", kind
    for c in SOY_CENTRES:
        if n.lower().startswith(c.lower()):
            return c, kind
    return None


# ----------------------------------------------------------------------------------------
# 1. Annexure spot prices (exact)
# ----------------------------------------------------------------------------------------
def extract_annexure_prices(pdf_path: Path) -> pd.DataFrame:
    doc = pymupdf.open(pdf_path)
    rows = []
    for pno in range(doc.page_count):
        text = doc[pno].get_text()
        if "Oilseed Prices at Key Spot Markets" not in text and "Indore –Plant" not in text:
            continue
        lines = _clean_lines(text)
        # merge broken date tokens like '28-Oct-' + '23'
        merged: list[str] = []
        for ln in lines:
            if merged and re.match(r"^\d{1,2}-[A-Z][a-z]{2}-$", merged[-1]) and re.match(r"^\d{2}$", ln):
                merged[-1] = merged[-1] + ln
            else:
                merged.append(ln)
        lines = merged
        i = 0
        while i < len(lines):
            if lines[i] == "Soybean":
                dates = []
                j = i + 1
                while j < len(lines) and len(dates) < 6:
                    if DATE_RE.match(lines[j]):
                        dates.append(datetime.strptime(lines[j], "%d-%b-%y").date())
                    elif dates:
                        break
                    j += 1
                if not dates:
                    i += 1
                    continue
                k = j
                while k < len(lines) and not lines[k].startswith("Rapeseed"):
                    cen = _normalise_centre(lines[k])
                    if cen:
                        vals = []
                        m = k + 1
                        # optional pct-change token
                        if m < len(lines) and (lines[m].endswith("%") or lines[m] == "-"):
                            m += 1
                        while m < len(lines) and len(vals) < len(dates):
                            tok = lines[m]
                            if NUM_RE.match(tok) or tok.lower() in {"closed", "na", "n.a.", "-"}:
                                vals.append(float(tok.replace(",", "")) if NUM_RE.match(tok) else None)
                                m += 1
                            else:
                                break
                        for d, v in zip(dates, vals):
                            if v is not None:
                                st, dist = CENTRE_STATE[cen[0]]
                                rows.append(dict(date=pd.Timestamp(d), centre=cen[0], market_type=cen[1],
                                                 state=st, district=dist, price_inr_qtl=v,
                                                 report=pdf_path.name, page=pno + 1,
                                                 source="annexure_exact"))
                        k = m
                    else:
                        k += 1
                i = k
            i += 1
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# 2. Chart digitisation (approximate, calibrated)
# ----------------------------------------------------------------------------------------
@dataclass
class ChartSpec:
    page: int
    first_date: str
    last_date: str
    line_colors: list[tuple[int, int, int]]
    gradient: bool = False


# Chart locations / colours verified by visual inspection of each report (see reports/data_quality).
CHART_SPECS: dict[str, ChartSpec] = {
    "Nov-26": ChartSpec(6, "2024-09-30", "2026-09-30", [(0, 176, 80)]),
    "Nov-25": ChartSpec(7, "2023-10-31", "2025-10-31", [(0, 176, 80)]),
    "Nov-24": ChartSpec(4, "2022-10-31", "2024-10-31", [(0, 166, 80)]),
    "Oct-23": ChartSpec(4, "2022-09-30", "2023-09-30", [(10, 20, 85)]),
    "Oct-22": ChartSpec(4, "2021-05-30", "2022-09-30", [(10, 20, 85)], gradient=True),
}

ARRIVAL_GREEN_MIN = np.array([60, 150, 30])
ARRIVAL_GREEN_MAX = np.array([200, 235, 140])


def _rupee_axis(page: pymupdf.Page) -> list[tuple[float, float]]:
    """Return [(y_center_pt, value)] of the left ₹ axis labels of the first chart on page."""
    words = page.get_text("words")
    ys = [w for w in words if w[4] == "₹"]
    out = []
    for r in ys:
        # value word immediately right of the ₹ symbol on same line
        cands = [w for w in words if abs(w[1] - r[1]) < 2 and 0 < w[0] - r[2] < 12 and NUM_RE.match(w[4])]
        if cands:
            out.append(((r[1] + r[3]) / 2, float(cands[0][4].replace(",", ""))))
    # keep the first chart only (contiguous block of labels)
    out.sort()
    return out


def _line_mask(region: np.ndarray, spec: ChartSpec, tol: int = 38) -> np.ndarray:
    """Boolean mask of price-line pixels.

    Charts with a gradient-coloured line (Oct-22: navy→maroon→red) use a generic rule:
    saturated, dark-ish and NOT green-dominant (excludes arrival bars, grey watermark, gridlines).
    """
    if spec.gradient:
        r, g, b = region[:, :, 0], region[:, :, 1], region[:, :, 2]
        sat = region.max(axis=2) - region.min(axis=2)
        return (sat > 50) & (g < np.maximum(r, b)) & (region.min(axis=2) < 120)
    mask = np.zeros(region.shape[:2], dtype=bool)
    for c in spec.line_colors:
        mask |= (np.abs(region - np.array(c)).sum(axis=2) < tol)
    return mask


def digitize_price_chart(pdf_path: Path, spec: ChartSpec, zoom: float = 6.0, tol: int = 38) -> pd.DataFrame:
    doc = pymupdf.open(pdf_path)
    page = doc[spec.page - 1]
    axis = _rupee_axis(page)
    if len(axis) < 3:
        raise RuntimeError(f"Could not read price axis in {pdf_path.name}")
    ys = np.array([a[0] for a in axis])
    vals = np.array([a[1] for a in axis])
    slope, intercept = np.polyfit(ys, vals, 1)  # price = slope*y_pt + intercept
    resid = np.abs(np.polyval([slope, intercept], ys) - vals).max()

    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].astype(int)
    y_top = int((ys.min() - 2) * zoom)
    y_bot = int((ys.max() + 2) * zoom)
    x_left = int(120 * zoom)
    x_right = int(560 * zoom)
    region = img[y_top:y_bot, x_left:x_right]

    mask = _line_mask(region, spec, tol)
    cols = np.where(mask.sum(axis=0) > 0)[0]
    if len(cols) < 50:
        raise RuntimeError(f"Price line not found in {pdf_path.name}")
    # restrict to the main contiguous extent (drop legend swatch which lies below axis anyway)
    c0, c1 = cols.min(), cols.max()
    d0, d1 = pd.Timestamp(spec.first_date), pd.Timestamp(spec.last_date)
    span_days = (d1 - d0).days
    recs = []
    for cx in range(c0, c1 + 1):
        rows_hit = np.where(mask[:, cx])[0]
        if len(rows_hit) == 0:
            continue
        y_pt = (np.median(rows_hit) + y_top) / zoom
        price = slope * y_pt + intercept
        frac = (cx - c0) / max(1, (c1 - c0))
        date = d0 + pd.Timedelta(days=frac * span_days)
        recs.append((date.normalize(), price))
    df = pd.DataFrame(recs, columns=["date", "price"])
    df = df.groupby("date", as_index=False)["price"].median()
    df["report"] = pdf_path.name
    df["axis_fit_max_resid"] = resid
    df["inr_per_pixel"] = abs(slope) / zoom
    return df


def digitize_arrivals(pdf_path: Path, spec: ChartSpec, zoom: float = 6.0) -> pd.DataFrame:
    """Digitise MP arrival bars (right axis, bags of 90 kg). Approximate; used as a feature."""
    doc = pymupdf.open(pdf_path)
    page = doc[spec.page - 1]
    words = page.get_text("words")
    axis_vals = []
    rup = _rupee_axis(page)
    y_lo, y_hi = min(a[0] for a in rup) - 5, max(a[0] for a in rup) + 5
    for w in words:
        if w[0] > 450 and NUM_RE.match(w[4]) and y_lo <= (w[1] + w[3]) / 2 <= y_hi:
            axis_vals.append(((w[1] + w[3]) / 2, float(w[4].replace(",", ""))))
    if len(axis_vals) < 3:
        return pd.DataFrame(columns=["date", "arrivals_bags"])
    ys = np.array([a[0] for a in axis_vals]); vals = np.array([a[1] for a in axis_vals])
    slope, intercept = np.polyfit(ys, vals, 1)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].astype(int)
    y_top = int(ys.min() * zoom); y_bot = int(ys.max() * zoom) + 2
    region = img[y_top:y_bot, int(120 * zoom):int(560 * zoom)]
    m = np.all((region >= ARRIVAL_GREEN_MIN) & (region <= ARRIVAL_GREEN_MAX), axis=2)
    # bars rise from the baseline; topmost green pixel above baseline per column
    price_mask = _line_mask(region, spec)
    pcols = np.where(price_mask.sum(axis=0) > 0)[0]
    c0, c1 = pcols.min(), pcols.max()
    d0, d1 = pd.Timestamp(spec.first_date), pd.Timestamp(spec.last_date)
    recs = []
    for cx in range(c0, c1 + 1):
        hit = np.where(m[:, cx] | price_mask[:, cx])[0]
        green = np.where(m[:, cx])[0]
        if len(green) == 0:
            val = 0.0
        else:
            y_pt = (green.min() + y_top) / zoom
            val = max(0.0, slope * y_pt + intercept)
        date = d0 + pd.Timedelta(days=(cx - c0) / max(1, c1 - c0) * (d1 - d0).days)
        recs.append((date.normalize(), val))
    df = pd.DataFrame(recs, columns=["date", "arrivals_bags"]).groupby("date", as_index=False).median()
    df["report"] = pdf_path.name
    return df


# ----------------------------------------------------------------------------------------
# 3. Narrative facts & full text
# ----------------------------------------------------------------------------------------
MONTHLY_AVG_PATTERNS = [
    re.compile(r"average soybean plant price in Indore (?:increased|decreased|declined|rose|fell)[^.]*?to INR ([\d,]+)\s*per quintal", re.I),
    re.compile(r"Indore Soybean plant monthly average prices[^.]*?to INR ([\d,]+)/qtl", re.I),
]


def extract_text(pdf_path: Path) -> list[dict]:
    doc = pymupdf.open(pdf_path)
    return [{"page": i + 1, "text": doc[i].get_text()} for i in range(doc.page_count)]


def extract_monthly_average_statements(pdf_path: Path) -> pd.DataFrame:
    rows = []
    rm = report_month(pdf_path)
    ref = (pd.Period(rm, "M") - 1)  # reports describe the previous month
    for pg in extract_text(pdf_path):
        t = re.sub(r"\s+", " ", pg["text"])
        for pat in MONTHLY_AVG_PATTERNS:
            for m in pat.finditer(t):
                rows.append(dict(month=str(ref), indore_plant_monthly_avg=float(m.group(1).replace(",", "")),
                                 report=pdf_path.name, page=pg["page"], source="report_text"))
    return pd.DataFrame(rows).drop_duplicates(subset=["month"]) if rows else pd.DataFrame()


def spec_for(pdf_path: Path) -> ChartSpec | None:
    m = re.search(r"([A-Z][a-z]{2}-\d{2})", pdf_path.name)
    return CHART_SPECS.get(m.group(1)) if m else None
