"""Download and cache data from the EIA Open Data API (v2).

Two datasets are used:
  1. Weekly working gas in underground storage, Lower 48 states (Bcf).
     EIA series NW2_EPG0_SWO_R48_BCF. Each row is dated by the week-ending
     Friday; the report is published the following Thursday at 10:30 ET.
  2. Daily NYMEX Henry Hub natural gas futures settlement prices ($/MMBtu)
     for contract 1 (front month) and contract 2 (second month).
     EIA series RNGC1 and RNGC2.

Downloads are cached as CSV files in data/raw so you only hit the API once.
If the API ever changes, you can also download the series by hand from the
EIA website and save them in data/raw with the same column names
(period, value) and the pipeline will use them.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests

from .features import NYMEX_BDAY

API_ROOT = "https://api.eia.gov/v2"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

STORAGE = {"route": "natural-gas/stor/wkly", "series": "NW2_EPG0_SWO_R48_BCF", "frequency": "weekly"}
FUTURES = {
    "c1": {"route": "natural-gas/pri/fut", "series": "RNGC1", "frequency": "daily"},
    "c2": {"route": "natural-gas/pri/fut", "series": "RNGC2", "frequency": "daily"},
}


def _api_key() -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    except ImportError:
        pass
    key = os.getenv("EIA_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "No EIA API key found. Copy .env.example to .env and add your key "
            "(free from https://www.eia.gov/opendata/register.php)."
        )
    return key


def fetch_series(route: str, series: str, frequency: str, start: str) -> pd.Series:
    """Download one EIA series as a pandas Series indexed by date."""
    key = _api_key()
    rows, offset, page = [], 0, 5000
    while True:
        params = {
            "api_key": key,
            "frequency": frequency,
            "data[0]": "value",
            "facets[series][]": series,
            "start": start,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": page,
        }
        resp = requests.get(f"{API_ROOT}/{route}/data/", params=params, timeout=60)
        resp.raise_for_status()
        batch = resp.json().get("response", {}).get("data", [])
        rows.extend(batch)
        if len(batch) < page:
            break
        offset += page
    if not rows:
        raise RuntimeError(
            f"EIA returned no data for series {series} on route {route}. "
            "Check the series ID in the EIA API browser (https://www.eia.gov/opendata/browser/)."
        )
    df = pd.DataFrame(rows)
    out = pd.Series(pd.to_numeric(df["value"], errors="coerce").values,
                    index=pd.to_datetime(df["period"]), name=series)
    return out.dropna().sort_index()


def _cached(name: str, spec: dict, start: str, refresh: bool) -> pd.Series:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path, parse_dates=["period"])
        return pd.Series(df["value"].values, index=df["period"], name=name).sort_index()
    s = fetch_series(spec["route"], spec["series"], spec["frequency"], start)
    s.rename(name).rename_axis("period").reset_index(name="value").to_csv(path, index=False)
    return s.rename(name)


def load_storage(start: str = "2010-01-01", refresh: bool = False) -> pd.Series:
    """Weekly Lower 48 working gas in storage (Bcf), indexed by week-ending date."""
    return _cached("storage_l48", STORAGE, start, refresh).rename("storage")


def drop_holiday_rows(prices: pd.DataFrame) -> pd.DataFrame:
    """Remove rows dated on exchange holidays. EIA has some of these in 2014, 2018
    and 2019; they repeat the previous close and would create false 0% returns."""
    trading_days = pd.date_range(prices.index.min(), prices.index.max(), freq=NYMEX_BDAY)
    return prices[prices.index.isin(trading_days)]


def load_futures(start: str = "2010-01-01", refresh: bool = False) -> pd.DataFrame:
    """Daily front (c1) and second (c2) month Henry Hub futures prices."""
    c1 = _cached("futures_c1", FUTURES["c1"], start, refresh).rename("c1")
    c2 = _cached("futures_c2", FUTURES["c2"], start, refresh).rename("c2")
    prices = pd.concat([c1, c2], axis=1).dropna()
    return drop_holiday_rows(prices[(prices > 0).all(axis=1)])
