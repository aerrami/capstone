"""Feature engineering for the Ridge baseline and downstream models."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load_housing_stock, load_panel

NUMERIC_FEATS: list[str] = [
    "log_listings",
    "Avg Bedrooms",
    "str_share_2025",
    "str_growth_2019_2025",
    "seasonal_share",
    "year",
]
CAT_FEATS: list[str] = ["County", "season"]
TARGET: str = "log_revenue"


def season(month: int) -> str:
    """Vermont STR season bin for a numeric month 1..12."""
    if month in (12, 1, 2, 3):
        return "winter_ski"
    if month in (4, 5):
        return "mud_season"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10):
        return "foliage"
    return "shoulder"


def clean_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Module 20.1 cleaning: Town-grain only, dedup, drop unused columns, impute bedrooms."""
    df = panel[panel["Geography Type"] == "Town"].copy()
    df = df.drop_duplicates(subset=["Town", "County", "Reporting Month"])
    df = df.drop(
        columns=["Avg Revenue", "Month", "Year", "Geography Type"],
        errors="ignore",
    )
    if df["Avg Bedrooms"].isna().any():
        df["Avg Bedrooms"] = df.groupby("Town")["Avg Bedrooms"].transform(
            lambda s: s.fillna(s.median())
        )
        df["Avg Bedrooms"] = df["Avg Bedrooms"].fillna(df["Avg Bedrooms"].median())
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add log transforms, year/month, and season bin."""
    df = df.copy()
    df["log_revenue"] = np.log1p(df["Median Revenue"])
    df["log_listings"] = np.log1p(df["Total Active Listings"])
    df["year"] = df["Reporting Month"].dt.year
    df["month"] = df["Reporting Month"].dt.month
    df["season"] = df["month"].map(season)
    return df


def merge_housing_stock(
    df: pd.DataFrame, stock: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Merge VHFA housing-stock totals and derive str_share, seasonal_share."""
    if stock is None:
        stock = load_housing_stock()
    slim = stock[
        [
            "Location",
            "STR % of All Homes 2025",
            "% change in STRs 2019-2025",
            "All homes (Occupied and Vacant)",
            "Seasonal Homes",
        ]
    ].rename(
        columns={
            "Location": "Town",
            "STR % of All Homes 2025": "str_share_2025",
            "% change in STRs 2019-2025": "str_growth_2019_2025",
            "All homes (Occupied and Vacant)": "all_homes",
            "Seasonal Homes": "seasonal_homes",
        }
    )
    out = df.merge(slim, on="Town", how="left")
    out["seasonal_share"] = out["seasonal_homes"] / out["all_homes"]
    return out


def build_training_frame() -> pd.DataFrame:
    """End-to-end: load panel -> clean -> engineer -> merge stock -> drop missing stock."""
    panel = load_panel()
    df = clean_panel(panel)
    df = engineer_features(df)
    df = merge_housing_stock(df)
    return df.dropna(
        subset=["str_share_2025", "str_growth_2019_2025", "seasonal_share"]
    ).reset_index(drop=True)
