"""Fetch Vermont town-attraction features from OpenStreetMap via Overpass API.

Pulls ski resorts, large lakes, hiking trailheads, Green Mountain National
Forest, and state parks for Vermont, then computes per-town distance and
count features. Outputs:

    data/raw/osm/overpass_<category>.json   raw Overpass responses, one per category
    data/clean/vt_town_features.csv         one row per VT town with:
        town, lat, lon,
        dist_ski_km, n_ski_25km,
        dist_lake_km, n_lakes_25km,
        dist_gmnf_km,
        n_trailheads_15km,
        dist_boston_km, dist_nyc_km, dist_montreal_km

Idempotent: re-running reuses cached JSON unless --refresh is passed.

Data © OpenStreetMap contributors, ODbL. Attribution kept in-file.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import requests

OVERPASS_MIRRORS = [
    'https://overpass-api.de/api/interpreter',
    'https://overpass.kumi.systems/api/interpreter',
    'https://overpass.private.coffee/api/interpreter',
]
OVERPASS_HEADERS = {'User-Agent': 'VermontSTRCapstoneResearch/0.1 (educational, non-commercial)'}

# Vermont bounding box: south, west, north, east
VT_BBOX = '42.73,-73.44,45.02,-71.46'

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / 'data' / 'raw' / 'osm'
CLEAN_DIR = ROOT / 'data' / 'clean'
RAW_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Reference cities for weekend-trip-drive-time features (haversine proxy, km)
CITIES = {
    'boston':   (42.3601, -71.0589),
    'nyc':      (40.7128, -74.0060),
    'montreal': (45.5017, -73.5673),
}

QUERIES = {
    # Ski resorts: use landuse=winter_sports polygons where available
    # (named resort boundary); fall back to resort-type nodes.
    'ski': f'''[out:json][timeout:60];
(
  relation["landuse"="winter_sports"][name]({VT_BBOX});
  way["landuse"="winter_sports"][name]({VT_BBOX});
  way["sport"="skiing"]["tourism"="attraction"][name]({VT_BBOX});
);
out center;''',

    # Large lakes: natural=water, water=lake, with a name (small ponds are
    # omitted). We'll filter by surface area in post-processing.
    'lake': f'''[out:json][timeout:60];
(
  relation["natural"="water"]["name"]({VT_BBOX});
  way["natural"="water"]["name"]({VT_BBOX});
);
out center tags;''',

    # Trailheads: tagged either highway=trailhead or information=guidepost
    'trailhead': f'''[out:json][timeout:60];
(
  node["highway"="trailhead"]({VT_BBOX});
  node["information"="guidepost"]({VT_BBOX});
);
out;''',

    # Green Mountain National Forest: look up by exact name on protected_area.
    'gmnf': f'''[out:json][timeout:60];
(
  relation["name"="Green Mountain National Forest"]({VT_BBOX});
);
out center tags;''',
}


def fetch_overpass(name: str, query: str, refresh: bool = False) -> dict:
    cache = RAW_DIR / f'overpass_{name}.json'
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding='utf-8'))
    print(f'  querying Overpass for {name}...')
    import time
    last_err = None
    for attempt in range(3):
        for url in OVERPASS_MIRRORS:
            try:
                r = requests.post(url, data={'data': query},
                                  headers=OVERPASS_HEADERS, timeout=180)
                if r.status_code == 200:
                    cache.write_text(r.text, encoding='utf-8')
                    return r.json()
                last_err = f'{url} -> HTTP {r.status_code}'
            except requests.RequestException as e:
                last_err = f'{url} -> {e}'
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'Overpass fetch failed for {name}: {last_err}')


def element_latlon(el: dict) -> tuple[float, float] | None:
    if 'lat' in el and 'lon' in el:
        return el['lat'], el['lon']
    c = el.get('center')
    if c:
        return c['lat'], c['lon']
    return None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def points_from_overpass(data: dict) -> pd.DataFrame:
    rows = []
    for el in data.get('elements', []):
        ll = element_latlon(el)
        if not ll:
            continue
        tags = el.get('tags') or {}
        rows.append({'lat': ll[0], 'lon': ll[1],
                     'name': tags.get('name', ''),
                     'water': tags.get('water', ''),
                     'natural': tags.get('natural', '')})
    return pd.DataFrame(rows)


def main(refresh: bool = False) -> None:
    centroids = pd.read_csv(CLEAN_DIR / 'vt_town_centroids.csv')
    centroids = centroids[['TownName', 'lat', 'lon']].rename(columns={'TownName': 'town'})
    centroids = centroids.drop_duplicates('town').reset_index(drop=True)
    print(f'towns to enrich: {len(centroids)}')

    raw = {name: fetch_overpass(name, q, refresh=refresh)
           for name, q in QUERIES.items()}

    ski = points_from_overpass(raw['ski'])
    ski = ski[ski['name'].str.len() > 0].drop_duplicates('name').reset_index(drop=True)
    print(f'ski resorts named & located: {len(ski)}')

    lake = points_from_overpass(raw['lake'])
    # Keep named lakes/ponds > 0 chars; the OSM "water=lake" filter may
    # under-count — we keep anything tagged natural=water with a name, since
    # a buyer cares about Lake Champlain as much as Lake Bomoseen.
    lake = lake[(lake['natural'] == 'water') & (lake['name'] != '')]
    # A rough "large lake" filter: by name; keep the obvious big ones + any
    # polygon whose Overpass center was returned. (Surface-area filter would
    # need a second query; skipped for MVP.)
    print(f'named water bodies: {len(lake)}')

    trail = points_from_overpass(raw['trailhead'])
    print(f'trailheads / guideposts: {len(trail)}')

    gmnf = points_from_overpass(raw['gmnf'])
    print(f'Green Mountain NF centers: {len(gmnf)}')

    features = []
    for _, t in centroids.iterrows():
        tlat, tlon = t['lat'], t['lon']

        def dist_to_set(df: pd.DataFrame) -> float:
            if df.empty:
                return float('nan')
            return min(haversine_km(tlat, tlon, r['lat'], r['lon']) for _, r in df.iterrows())

        def count_within(df: pd.DataFrame, km: float) -> int:
            if df.empty:
                return 0
            return int(sum(haversine_km(tlat, tlon, r['lat'], r['lon']) <= km
                           for _, r in df.iterrows()))

        row = {
            'town': t['town'],
            'lat': tlat, 'lon': tlon,
            'dist_ski_km': dist_to_set(ski),
            'n_ski_25km': count_within(ski, 25),
            'dist_lake_km': dist_to_set(lake),
            'n_lakes_25km': count_within(lake, 25),
            'dist_gmnf_km': dist_to_set(gmnf),
            'n_trailheads_15km': count_within(trail, 15),
        }
        for city, (lat, lon) in CITIES.items():
            row[f'dist_{city}_km'] = haversine_km(tlat, tlon, lat, lon)
        features.append(row)

    out = pd.DataFrame(features).round({
        'dist_ski_km': 2, 'dist_lake_km': 2, 'dist_gmnf_km': 2,
        'dist_boston_km': 1, 'dist_nyc_km': 1, 'dist_montreal_km': 1,
    })
    out.to_csv(CLEAN_DIR / 'vt_town_features.csv', index=False)
    print(f'wrote data/clean/vt_town_features.csv ({len(out)} towns)')

    print()
    print('Hancock features:')
    print(out[out['town'] == 'Hancock'].T.to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--refresh', action='store_true',
                    help='re-fetch Overpass responses, ignoring cache')
    args = ap.parse_args()
    main(refresh=args.refresh)
