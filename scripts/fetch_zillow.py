"""Fetch Zillow Research city-level ZHVI and ZORI, keep Vermont only.

Source: Zillow Research, https://www.zillow.com/research/data/
License: free to download and use for non-commercial purposes per the Zillow
         Research terms. Not redistributed in this repo in raw form; only the
         Vermont slice (data/clean/zillow_vt_*.csv) is committed.

Outputs (written on each run):
    data/raw/zillow/City_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv
    data/raw/zillow/City_zori_uc_sfrcondomfr_sm_month.csv
    data/clean/zillow_vt_zhvi.csv       long format: (town, month, zhvi)
    data/clean/zillow_vt_zori.csv       long format: (town, month, zori)
"""
from __future__ import annotations

from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

ZILLOW_BASE = 'https://files.zillowstatic.com/research/public_csvs'
FILES = {
    'zhvi': f'{ZILLOW_BASE}/zhvi/City_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv',
    'zori': f'{ZILLOW_BASE}/zori/City_zori_uc_sfrcondomfr_sm_month.csv',
}

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / 'data' / 'raw' / 'zillow'
CLEAN_DIR = ROOT / 'data' / 'clean'
RAW_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)


def _download(url: str, dest: Path) -> None:
    # Zillow blocks the stock Python urllib UA; a generic browser UA passes.
    req = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urlopen(req, timeout=120) as r, dest.open('wb') as fh:
        total = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
    print(f'  wrote {dest.name}: {total / 1e6:.1f} MB')


def _vt_long(raw_path: Path, value_name: str) -> pd.DataFrame:
    """Load a wide Zillow CSV, filter to Vermont, pivot to long format."""
    df = pd.read_csv(raw_path)
    vt = df[df['State'] == 'VT'].copy()

    id_cols = ['RegionID', 'RegionName', 'State', 'CountyName', 'Metro']
    id_cols = [c for c in id_cols if c in vt.columns]
    month_cols = [c for c in vt.columns if c not in id_cols
                  and c not in ('SizeRank', 'RegionType', 'StateName')]

    long = vt.melt(id_vars=id_cols, value_vars=month_cols,
                   var_name='month', value_name=value_name)
    long['month'] = pd.to_datetime(long['month'], errors='coerce')
    long = long.dropna(subset=['month', value_name])
    long = long.rename(columns={'RegionName': 'town', 'CountyName': 'county'})
    return long[['town', 'county', 'month', value_name]].sort_values(['town', 'month'])


def main() -> None:
    for name, url in FILES.items():
        dest = RAW_DIR / url.rsplit('/', 1)[-1]
        print(f'fetching {name} -> {dest.name}')
        _download(url, dest)

    zhvi = _vt_long(RAW_DIR / FILES['zhvi'].rsplit('/', 1)[-1], 'zhvi')
    zori = _vt_long(RAW_DIR / FILES['zori'].rsplit('/', 1)[-1], 'zori')
    zhvi.to_csv(CLEAN_DIR / 'zillow_vt_zhvi.csv', index=False)
    zori.to_csv(CLEAN_DIR / 'zillow_vt_zori.csv', index=False)

    def _summary(df: pd.DataFrame, name: str) -> None:
        print(f'{name}: {len(df):,} rows, {df["town"].nunique()} towns, '
              f'{df["month"].min():%Y-%m} -> {df["month"].max():%Y-%m}')

    _summary(zhvi, 'VT ZHVI')
    _summary(zori, 'VT ZORI')


if __name__ == '__main__':
    main()
