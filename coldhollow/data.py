"""Data loaders for the ColdHollow STR analysis pipeline.

All CSVs are read from the repo's `data/clean/` directory. Override with the
``COLDHOLLOW_CLEAN_DIR`` environment variable, or pass an explicit path to the
``clean_dir`` argument of any loader.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

_DEFAULT_CLEAN = Path(__file__).resolve().parent.parent / "data" / "clean"
CLEAN_DIR = Path(os.environ.get("COLDHOLLOW_CLEAN_DIR", _DEFAULT_CLEAN))


def _csv(name: str, clean_dir: Path | str | None = None, **kw) -> pd.DataFrame:
    base = Path(clean_dir) if clean_dir is not None else CLEAN_DIR
    return pd.read_csv(base / name, **kw)


def load_panel(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """VHFA town x month panel: median revenue, occupancy, listings, reservations."""
    return _csv(
        "vhfa_sheet1.csv",
        clean_dir=clean_dir,
        parse_dates=["Reporting Month", "Month", "Year"],
    )


def load_housing_stock(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """Per-town STR share of housing stock, growth 2019-2025, seasonal homes."""
    return _csv("vhfa_str_to_all_homes_by_town.csv", clean_dir=clean_dir)


def load_zhvi(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """Vermont ZHVI (Zillow home value index): town x month."""
    return _csv("zillow_vt_zhvi.csv", clean_dir=clean_dir, parse_dates=["month"])


def load_zori(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """Vermont ZORI (Zillow observed rent index): town x month, 10 towns."""
    return _csv("zillow_vt_zori.csv", clean_dir=clean_dir, parse_dates=["month"])


def load_osm_features(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """Per-town OSM-derived attraction features: ski, lake, trail, drive-time."""
    return _csv("vt_town_features.csv", clean_dir=clean_dir)


def load_mortgage_rates(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """FRED MORTGAGE30US monthly series."""
    return _csv(
        "fred_mortgage_30y.csv",
        clean_dir=clean_dir,
        parse_dates=["Reporting Month"],
    )


def load_property_tax(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """Per-town Vermont property tax rates (education + municipal)."""
    return _csv("vt_property_tax.csv", clean_dir=clean_dir)


def load_rooms_tax(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """Vermont towns with 1% local-option rooms tax on top of the 9% state rate."""
    return _csv("vt_rooms_tax.csv", clean_dir=clean_dir)


def load_cash_flow(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """Per-town Phase 2c pro-forma: ZHVI, revenue, tax, mortgage, cash-on-cash, DSCR."""
    return _csv("vt_town_cash_flow.csv", clean_dir=clean_dir)


def load_vhfa_zhvi_merged(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """Phase 2a merged panel: VHFA x Zillow inner-join on (town, month)."""
    return _csv(
        "vhfa_zhvi_merged.csv",
        clean_dir=clean_dir,
        parse_dates=["Reporting Month"],
    )
