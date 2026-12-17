"""Fetch operating-cost signals for the Vermont STR investment model (Phase 2c).

Three streams, three authoritative sources:

  1. FRED 30-year fixed mortgage rate      -> data/clean/fred_mortgage_30y.csv
  2. VT education + municipal property tax -> data/clean/vt_property_tax.csv
  3. VT local-option rooms tax             -> data/clean/vt_rooms_tax.csv

Each public data source:
  - Federal Reserve Bank of St. Louis (FRED), series MORTGAGE30US
  - Vermont Department of Taxes (ed-rates XLSX and PVR 2025 supplemental XLSX)
  - Vermont Department of Taxes, Local Option Tax page (HTML tables)

Re-running is cheap: XLSX/CSV downloads are cached under data/raw/vt_tax/ and
data/raw/fred/. Pass --refresh to force a re-download.
"""
from __future__ import annotations

import argparse
import io
import re
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import requests

UA = {'User-Agent': 'VermontSTRCapstoneResearch/0.1 (educational, non-commercial)'}

ROOT = Path(__file__).resolve().parent.parent
RAW_TAX = ROOT / 'data' / 'raw' / 'vt_tax'
RAW_FRED = ROOT / 'data' / 'raw' / 'fred'
CLEAN = ROOT / 'data' / 'clean'
for d in (RAW_TAX, RAW_FRED, CLEAN):
    d.mkdir(parents=True, exist_ok=True)

FRED_URL = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US'
VT_ED_RATES_URL = (
    'https://tax.vermont.gov/sites/tax/files/documents/FY26EdTaxRates_081825.xlsx'
)
VT_MUNICIPAL_RATES_URL = (
    'https://tax.vermont.gov/sites/tax/files/documents/'
    '2025-tax-rates-taxes-and-tax-rates-by-county.xlsx'
)
VT_LOCAL_OPTION_URL = 'https://tax.vermont.gov/business/local-option-tax'


def get(url: str, cache: Path, refresh: bool = False) -> bytes:
    if cache.exists() and not refresh:
        return cache.read_bytes()
    print(f'  fetching {url}')
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    cache.write_bytes(r.content)
    return r.content


def fetch_mortgage(refresh: bool = False) -> pd.DataFrame:
    """Weekly MORTGAGE30US -> monthly average, as a DataFrame."""
    content = get(FRED_URL, RAW_FRED / 'mortgage30us.csv', refresh=refresh)
    df = pd.read_csv(io.BytesIO(content), parse_dates=['observation_date'])
    df = df.rename(columns={'observation_date': 'date',
                             'MORTGAGE30US': 'rate_30y_pct'})
    df = df.dropna(subset=['rate_30y_pct'])
    monthly = (df.set_index('date')['rate_30y_pct']
                 .resample('MS').mean()
                 .round(3)
                 .reset_index()
                 .rename(columns={'date': 'Reporting Month'}))
    out = CLEAN / 'fred_mortgage_30y.csv'
    monthly.to_csv(out, index=False)
    print(f'  wrote {out.relative_to(ROOT)} ({len(monthly):,} monthly rows)')
    return monthly


def fetch_property_tax(refresh: bool = False) -> pd.DataFrame:
    """Combine FY26 education rates and 2025 municipal rates -> per-town total."""
    # FY26 Education: Town, CLA, District Rate, Homestead Rate, Nonhomestead Rate
    ed_bytes = get(VT_ED_RATES_URL, RAW_TAX / 'FY26EdTaxRates.xlsx', refresh=refresh)
    ed = pd.read_excel(io.BytesIO(ed_bytes))
    ed = ed.rename(columns={
        'Town': 'town',
        'CLA': 'cla',
        'Homestead Rate': 'ed_homestead_rate',
        'Nonhomestead Rate': 'ed_nonhomestead_rate',
    })[['town', 'cla', 'ed_homestead_rate', 'ed_nonhomestead_rate']].dropna(subset=['town'])

    # 2025 PVR supplemental: Town Name, Municipal Tax Rate (header on row 1)
    muni_bytes = get(VT_MUNICIPAL_RATES_URL,
                     RAW_TAX / '2025_taxes_and_tax_rates_by_county.xlsx',
                     refresh=refresh)
    muni = pd.read_excel(io.BytesIO(muni_bytes), header=1)
    muni = muni.rename(columns={
        'Town Name': 'town',
        'County Name': 'county',
        'Municipal Tax Rate': 'municipal_rate',
        'Local Agreement Tax Rate': 'local_agreement_rate',
    })
    # Drop the sub-district rows (district 0 = whole town); keep one row per town.
    muni = muni[muni['District ID'] == 0].copy()
    muni = muni[['town', 'county', 'municipal_rate', 'local_agreement_rate']]

    df = muni.merge(ed, on='town', how='outer')
    df['total_homestead_rate']    = df['ed_homestead_rate']    + df['municipal_rate'].fillna(0) + df['local_agreement_rate'].fillna(0)
    df['total_nonhomestead_rate'] = df['ed_nonhomestead_rate'] + df['municipal_rate'].fillna(0) + df['local_agreement_rate'].fillna(0)
    df = df.round({'cla': 4, 'municipal_rate': 4, 'local_agreement_rate': 4,
                   'ed_homestead_rate': 4, 'ed_nonhomestead_rate': 4,
                   'total_homestead_rate': 4, 'total_nonhomestead_rate': 4})
    out = CLEAN / 'vt_property_tax.csv'
    df.to_csv(out, index=False)
    print(f'  wrote {out.relative_to(ROOT)} ({len(df):,} towns)')
    return df


class _TableGrabber(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables, self.row, self.cell = [], None, None
        self.in_table = False
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == 'table':
            self.in_table = True
            self.tables.append([])
        elif tag == 'tr' and self.in_table:
            self.row = []
        elif tag in ('td', 'th') and self.in_table:
            self.in_cell = True
            self.cell = []

    def handle_endtag(self, tag):
        if tag == 'table':
            self.in_table = False
        elif tag == 'tr' and self.row is not None:
            self.tables[-1].append(self.row); self.row = None
        elif tag in ('td', 'th') and self.cell is not None:
            self.in_cell = False
            if self.row is not None:
                self.row.append(' '.join(self.cell).strip())
            self.cell = None

    def handle_data(self, data):
        if self.in_cell:
            self.cell.append(data)


def fetch_rooms_tax(refresh: bool = False) -> pd.DataFrame:
    """Scrape VT Dept of Taxes Local Option Tax page for 1% rooms-tax towns.

    Two tables on that page cover rooms:
      - Table index 1: Meals + Alcohol + Rooms (all three)
      - Table index 2: Rooms only
    Both impose a 1% local option rooms tax on top of the 9% state rate.
    """
    content = get(VT_LOCAL_OPTION_URL,
                  RAW_TAX / 'local_option_tax_page.html',
                  refresh=refresh)
    parser = _TableGrabber()
    parser.feed(content.decode('utf-8', errors='replace'))
    tables = parser.tables
    rooms_sources = []
    for idx in (1, 2):
        if idx < len(tables) and tables[idx] and tables[idx][0][0].lower().startswith('munic'):
            for row in tables[idx][1:]:
                if len(row) >= 2 and row[0]:
                    rooms_sources.append({'town': row[0].strip().replace('\xa0', ' '),
                                           'local_option_effective': row[1].strip()})

    rooms = pd.DataFrame(rooms_sources).drop_duplicates('town').sort_values('town')
    rooms['has_local_option_rooms'] = 1
    rooms['total_rooms_tax_rate_pct'] = 10.0  # 9% state + 1% local

    out = CLEAN / 'vt_rooms_tax.csv'
    rooms.to_csv(out, index=False)
    print(f'  wrote {out.relative_to(ROOT)} ({len(rooms):,} towns with 1% rooms LOT)')
    return rooms


def main(refresh: bool = False) -> None:
    print('1/3 FRED 30-year mortgage rate')
    m = fetch_mortgage(refresh=refresh)
    print(f'   latest: {m.iloc[-1][["Reporting Month","rate_30y_pct"]].to_dict()}')
    print('2/3 VT property tax rates (education + municipal)')
    tax = fetch_property_tax(refresh=refresh)
    hancock = tax[tax['town'] == 'Hancock']
    if not hancock.empty:
        print(f'   Hancock: {hancock.iloc[0][["ed_nonhomestead_rate","municipal_rate","total_nonhomestead_rate"]].to_dict()}')
    print('3/3 VT local-option rooms tax')
    rooms = fetch_rooms_tax(refresh=refresh)
    print(f'   {len(rooms)} VT municipalities with 1% rooms local option')
    for t in rooms['town'].tolist():
        print(f'     {t}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--refresh', action='store_true',
                    help='re-fetch upstream files, ignoring cache')
    args = ap.parse_args()
    main(refresh=args.refresh)
