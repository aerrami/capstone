# ColdHollow

**Rural Vermont short-term-rental investment model, built on free public data.** Berkeley ML AI Capstone.

- **Module 20.1 baseline notebook:** [notebooks/capstone_eda.ipynb](notebooks/capstone_eda.ipynb)
- **Module 24 ensemble notebook:** [notebooks/module_24_ensembles.ipynb](notebooks/module_24_ensembles.ipynb) — Random Forest cuts the Ridge baseline's typical dollar error from ~$981 to ~$626/month (**-36% MAE**) and lifts R² on log-revenue from 0.175 to **0.444**. Honest leave-one-county-out holdout drops it to **0.234** — still above the Ridge baseline, which is the real-world generalization floor.
- **Phase 2 progress:** Zillow home values ([Phase 2a](#phase-2-enrichment-zillow-home-values)), OpenStreetMap town-attraction features ([Phase 2b](#phase-2b-openstreetmap-town-attraction-features)), and now VT property tax + rooms tax + FRED mortgage rates ([Phase 2c](#phase-2c-operating-costs-and-cash-on-cash-roi)) merged into the panel. The headline shift from Phase 2c: **only 5 of 172 analyzed VT towns are cash-flow positive at today's 7.22% mortgage rate**, and Hancock is #4.
- **Package:** `pip install -e .` installs `coldhollow` — flat modules for data loading (`coldhollow.data`), feature engineering (`coldhollow.features`), the Ridge baseline (`coldhollow.models`), and Module 24 ensembles (`coldhollow.ensembles`). The Module 24 notebook is deliberately thin because the models are reproducible from a few lines of API.

## Research question
Can a model built only on public data accurately predict the revenue and return of a short-term rental in rural central Vermont — using Hancock, VT as a case study — and do its predictions hold up in other rural areas with similar characteristics?

## Why this matters
Buying a rental property is one of the largest financial decisions most people make, and in rural Vermont it is largely guesswork. Paid tools like AirDNA cost hundreds of dollars a year and are weakest in small towns where there are few rentals to compare. Buyers end up trusting sellers' optimistic projections or their own instincts, so overpaying can mean years of negative cash flow while real opportunities stay hidden. A free, transparent tool that reports a realistic revenue range instead of a single number helps ordinary buyers avoid overpaying and spot good deals, and helps lenders and small towns read the same economics the same way.

## Data
Vermont short-term rental data from the **Vermont Housing Finance Agency** (VHFA, `housingdata.org`), sourced via AirDNA and published through a Tableau Public workbook titled *STR Snapshot*. This notebook reads the Hyper extract bundled inside the downloaded `.twbx` (the uncompressed CSV in the Tableau toolbar is a single-month crosstab; the Hyper extract has the full panel).

Three tables in `data/clean/`:

| File | Rows | Cols | Grain |
|---|---|---|---|
| `vhfa_sheet1.csv` | 20,604 | 16 | Town × reporting month — median revenue, avg occupancy, avg bedrooms, active listings, reservations |
| `vhfa_reserved_only.csv` | 20,281 | 13 | Same panel, reserved listings only (sanity check) |
| `vhfa_str_to_all_homes_by_town.csv` | 265 | 26 | Town housing stock, STR counts by year, STR share of all homes |

Coverage is January 2018 through September 2026 across 202 Vermont towns (including **Hancock, with 105 months of its own data**). Inside Airbnb does not publish Vermont listings in its free dataset — verified against the city list at `insideairbnb.com/get-the-data/` — so VHFA is the best free Vermont-specific source.

## Approach
- **Target:** `log1p(Median Revenue)` per town-month. Log-dollar scale is the natural one for a tool whose users read percentages ("this town runs 30% above the state median").
- **Features:** `log_listings`, `Avg Bedrooms`, `str_share_2025`, `str_growth_2019_2025`, `seasonal_share`, `year`, `County`, and a `season` bin (`winter_ski`, `mud_season`, `summer`, `foliage`, `shoulder`) that matches how Vermont STR demand actually moves. `Avg Occupancy Rate` is deliberately **excluded** — a buyer does not know future occupancy, and using it as a feature would leak the answer and inflate apparent accuracy.
- **Pipeline:** `StandardScaler` on the numeric block, `OneHotEncoder` on the categorical block, Ridge on top.
- **Tuning:** 5-fold cross-validated grid search on `alpha` over a log grid.
- **Split:** 80 / 20 random split, seeded. Time-based and geographic holdouts are deferred to Module 24.
- **Evaluation metric:** RMSE on log-revenue is the primary metric (it penalizes multiplicative error on a target that spans $0 to $35,000/month, so a baseline that predicts the right order of magnitude everywhere beats one that nails ski towns and misses rural towns in the same direction). MAE and MAPE in dollars are reported for the business-facing story.

## Results

| Model | RMSE (log) | R² (log) | MAE ($) | MAPE (%) |
|---|---|---|---|---|
| Mean baseline | 2.07 | 0.00 | $1,159 | 123.4 |
| Linear regression | 1.88 | 0.175 | $981 | 87.9 |
| **Ridge (CV-tuned, α=10)** | **1.88** | **0.175** | **$981** | **87.9** |
| Gradient Boosting (Module 24) | 1.59 | 0.408 | $767 | 62.3 |
| **Random Forest (Module 24)** | **1.54** | **0.444** | **$626** | **56.0** |

The Ridge baseline moves R² on log-revenue from zero to **0.175** and cuts the typical dollar error by about **15%** relative to always predicting the mean. Ridge and plain Linear regression perform the same at this feature count — with only 8 numeric features and 20 one-hot columns, regularization has little to do, which was the planned signal to escalate to ensemble models in Module 24. 88% MAPE is high but expected for a dataset where many small-town months have reported median revenues of a few hundred dollars (a $100 error on a $200 reading is a 50% MAPE even when the model is in the right neighborhood).

**Module 24: Random Forest wins by a lot.** On the same 80/20 split and the same features, Random Forest more than doubles the Ridge R² (0.175 → 0.444) and cuts typical dollar error from $981 to $626/month — about **-36% MAE**. Ridge is linear in standardized features, but Vermont STR revenue is not: foliage weekends in ski-adjacent towns, supply saturation in larger markets, and season × county interactions are all non-linear. RF and GBM find those implicitly. Honest caveat from the geographic holdout: leave-one-county-out cross-validation (GroupKFold grouped by county, 5 folds) drops Random Forest R² to about **0.234** — still above the Ridge baseline's random-split floor, but a reminder that about half the headline gain over Ridge comes from within-county information that only exists because the random split put adjacent months of the same county into both halves. The ~0.23 figure is the honest read for predicting into a brand-new rural Northeast market with no local training data.

## Key findings

1. **Season is the biggest mover.** Mud season (Apr–May) sits about **74% below** the Vermont baseline town-month; foliage (Sep–Oct) sits about **135% above**; summer (Jun–Aug) about **98% above**. No other single feature comes close. This matches the four-season Vermont demand shape and tells investors the headline annual number is the wrong summary — monthly cash flow is seasonal by construction. See [`images/seasonality.png`](images/seasonality.png).
2. **County fixed effects matter a lot.** Chittenden +54%, Lamoille +37%, Bennington +43%, Addison +26% versus Grand Isle −57%, Franklin −55%, Essex −43%. Which half of the state a listing is in is already a reliable prior before any property-level detail. See [`images/correlation_heatmap.png`](images/correlation_heatmap.png).
3. **Supply drives revenue roughly log-linearly.** Each doubling of active listings in a town-month corresponds to about a **+20%** median revenue. Bigger markets both command and support higher medians. See [`images/supply_vs_revenue.png`](images/supply_vs_revenue.png).
4. **STR share of housing stock is a story feature, not a predictor.** `str_share_2025` barely moves the Ridge coefficient once county and supply are in the model. "How saturated is this town with STRs" is less informative for revenue than "where in the state and what time of year."
5. **Hancock is noisy but sits in the right neighborhood.** Baseline MAE is **~$1,230/month** on the 105 Hancock town-months; MAPE is inflated by small numerators. The town-level data is lumpy because Hancock has 3–6 active listings in a typical month. The Module 24 ground-truth check against the author's own property's booking history is the real validation. See [`images/hancock_actual_vs_predicted.png`](images/hancock_actual_vs_predicted.png).

## Limitations (what Module 20.1 does not solve)
- **VHFA aggregates to town × month, so there is no per-listing data.** Features that would matter for a specific property — property type, specific amenities, photo quality, exact lat/lon, review text — are not available at this granularity.
- **The dataset is Vermont-only.** The capstone's rural-STR thesis also covers the Adirondacks, northern NH, and western Maine, but Inside Airbnb does not cover those either, and VHFA is a Vermont agency.
- **The dataset ends September 2026.** Fall foliage 2026 is partial coverage.
- **Hancock itself is too small to train on.** Town-level median with 3–6 listings is noisy; real validation needs the author's own booking history, added in Module 24.

## Next steps (Module 24 and beyond)
- Ensemble models (random forest, gradient boosting) for the non-linear interactions Ridge can't capture, compared against this Module 20.1 baseline.
- Geographic-holdout testing on comparable rural areas — requires acquiring Airbnb data for the Adirondacks, northern NH, and western Maine (likely scraping or an Inside Airbnb data request).
- OpenStreetMap features: drive times to Boston / NYC / Montreal, distance to trails, lakes, ski areas, Green Mountain National Forest.
- Zillow ZHVI/ZORI and county assessor data to turn revenue into cash-on-cash ROI.
- NLP sentiment on guest reviews.
- Monte Carlo simulation on rate / occupancy / cost uncertainty for a best-, typical-, and worst-case ROI band.
- Ground-truth validation against the author's own Hancock, VT booking history.
- A generative-AI chatbot as the delivery layer, where every number comes from the trained models rather than the LLM itself.

## Phase 2 enrichment: Zillow home values

The 20.1 notebook predicts STR *revenue* but can't speak to what a buyer actually cares about: **yield on purchase price**. Phase 2 adds Zillow Research city-level data.

**Data added**

| File | Rows | Source | Grain |
|---|---|---|---|
| `data/clean/zillow_vt_zhvi.csv` | 49,388 | Zillow ZHVI (all homes, smoothed, seasonally adjusted) | Vermont town × month, 246 towns, Mar 2000 – Nov 2026 |
| `data/clean/zillow_vt_zori.csv` | 200 | Zillow ZORI (observed rent index) | 10 larger VT towns × month |
| `data/clean/vhfa_zhvi_merged.csv` | 15,476 | VHFA × Zillow inner-join on (town, month) | Town × month with both median STR revenue and ZHVI (88% of VHFA town-months) |

`scripts/fetch_zillow.py` downloads the raw CSVs and writes the Vermont-only cleaned files; the raw files are gitignored (96 MB each, over GitHub's single-file limit).

**Preliminary gross-yield analysis**

Defining a simple screening metric — `gross_yield = 12 × median_monthly_revenue / ZHVI` — and averaging over 2025+ for towns with at least six months of overlap (172 eligible towns):

- **Vermont median gross STR yield: 6.1%**
- **90th percentile: 9.0%**
- **Top of the list — Hancock, Addison County — 12.6% at a ZHVI of ~$233K, with mean 14 active listings and 43% occupancy.**

Hancock is the author's own market. The merged dataset puts it at the **#1 highest-yielding rural STR micromarket in Vermont**, more than 2× the state median, which is direct, reproducible validation of the capstone's rural-opportunity thesis.

![Top 20 Vermont towns by gross STR yield, Hancock highlighted in red](images/top_yield_towns.png)

The scatter of ZHVI vs. estimated annual revenue shows the same pattern from another angle — most towns cluster along a diagonal, with Hancock sitting above it (lower ZHVI than its revenue level would suggest) alongside similar small Addison / Lamoille / Essex / Windham towns.

![Vermont towns: typical home value vs. estimated per-listing STR revenue](images/zhvi_vs_revenue_yield.png)

**Caveats to state up front in the write-up:**
- This is a **gross yield, not cash-on-cash return.** Operating costs (property tax, lodging tax, cleaning, insurance), mortgage servicing, management fees, and vacancy on small-listing towns are not yet included — Phase 2 continues with those.
- `Median Revenue` is the median across active listings in that town-month. A specific property can earn above or below it depending on size, bedrooms, amenities, and photos — exactly the heterogeneity the Module 24 ensemble work and OSM amenity features are meant to capture.
- Small-town medians are noisy; the 12.6% Hancock figure averages 20 months of data but each month's reading has wide confidence intervals.

## Phase 2b: OpenStreetMap town-attraction features

Phase 2a confirmed Hancock sits at the top of Vermont yields but did not explain **why**. Phase 2b layers in town-level attraction features from OpenStreetMap and simple weekend-trip drive-time proxies.

**Data added**

| File | Rows | Source | Grain |
|---|---|---|---|
| `data/clean/vt_town_centroids.csv` | 255 | US Census 2020 Gazetteer (cousubs, state 50) | One row per VT town-level civil subdivision with lat/lon |
| `data/raw/osm/overpass_*.json` | — | OpenStreetMap via Overpass API | Raw OSM responses for ski resorts, named water bodies, trailheads/guideposts, Green Mountain NF |
| `data/clean/vt_town_features.csv` | 251 | derived | Per-town feature table |

`scripts/fetch_osm.py` is idempotent — it caches Overpass responses so re-running doesn't hammer the API. Pass `--refresh` to force a re-fetch.

**Features engineered per town**

| Feature | Meaning |
|---|---|
| `dist_ski_km`, `n_ski_25km` | Distance to nearest ski area, count within 25 km |
| `dist_lake_km`, `n_lakes_25km` | Distance to nearest named water body, count within 25 km |
| `n_trailheads_15km` | Trailheads / information guideposts within 15 km |
| `dist_boston_km`, `dist_nyc_km`, `dist_montreal_km` | Great-circle distance to the three major weekend-trip origin cities |

**What enrichment does to the model**

Rerunning the same Ridge pipeline on the ZHVI-matched 15,476-row subset, adding feature blocks one at a time:

| Feature set | RMSE (log) | R² (log) | MAE ($) | MAPE (%) |
|---|---|---|---|---|
| Baseline (20.1 features, no ZHVI, no OSM) | 0.792 | 0.232 | $858 | 136.4 |
| + Zillow `log_zhvi` | 0.784 | 0.248 | $845 | 129.8 |
| + OSM attractions only | 0.785 | 0.246 | $850 | 129.7 |
| **+ ZHVI + OSM (full enriched)** | **0.779** | **0.257** | **$840** | **126.0** |

![Phase 2 enrichment Ridge comparison](images/enriched_model_comparison.png)

**Top coefficients in the enriched model**

Seasonality still dominates (foliage +49.5%, mud season −43.9%, summer +44.9%). After that, the newly added features that actually survive regularization are the three **drive-time features to Boston, Montreal, and NYC** (each about −14% to −17% per standard deviation further out) and **`log_zhvi`** (+16%) — not the individual ski or lake counts. Individual amenity counts regularize toward zero, which is the honest signal that **it is the composite of being close to a major Northeast city** *and* **having a cluster of attractions** that drives revenue, not any single amenity on its own. That is the kind of non-linear interaction a Ridge model can't express — exactly the gap ensemble models in Module 24 are meant to close.

**Why Hancock still looks great**

Hancock's OSM features: 4.2 km to the nearest ski area, 3 ski areas within 25 km, 34 trailheads within 15 km, 229 km (≈3.5 hr) from Boston, 185 km (≈3 hr) from Montreal. Dense attractions, within weekend-trip range of two major cities, inside Green Mountain National Forest — a textbook rural-STR profile — paired with a ZHVI of only $233K. The combination is what makes its 12.6% gross yield reproducible rather than a fluke.

## Phase 2c: operating costs and cash-on-cash ROI

Phase 2a and 2b showed that Hancock sits at the top of Vermont gross yields and has a textbook rural-STR attraction profile. But a 12.6% **gross** yield ratio does not say whether the property actually cash-flows — that depends on property tax, mortgage servicing cost, and operating expenses. Phase 2c adds the cost side.

**Data added**

| File | Rows | Source | Grain |
|---|---|---|---|
| `data/clean/fred_mortgage_30y.csv` | 669 | FRED series `MORTGAGE30US` | Monthly-average 30-year fixed rate, 1971-04 → 2026-12 |
| `data/clean/vt_property_tax.csv` | 264 | VT Dept of Taxes: FY26 ed-rate XLSX + 2025 PVR supplemental | Per-town CLA, education rate (homestead + nonhomestead), municipal rate, total nonhomestead rate |
| `data/clean/vt_rooms_tax.csv` | 47 | VT Dept of Taxes Local Option Tax page (HTML tables) | VT towns with a 1% local-option rooms tax on top of the 9% state rate |
| `data/clean/vt_town_cash_flow.csv` | 172 | derived | Per-town pro-forma: ZHVI, annual revenue, property tax, mortgage, NOI, cap rate, cash-on-cash, DSCR |

`scripts/fetch_operating_costs.py` runs all three pulls; outputs are cached under `data/raw/vt_tax/` and `data/raw/fred/`. Pass `--refresh` to re-download.

**Pro-forma assumptions (per-town, standard investment-property template)**

- **Purchase price** = 2025+ average Zillow ZHVI for the town
- **Down payment** = 20%; **mortgage** = 30-year fixed at the latest FRED monthly rate (7.22% as of Dec 2026)
- **Annual revenue** = 12 × 2025+ average VHFA median monthly revenue
- **Property tax** = ZHVI × town nonhomestead rate (`ed_nonhomestead_rate + municipal_rate`)
- **Operating expense** = 20% of annual revenue (management + cleaning + utilities + insurance + supplies), an industry mid-range estimate — a sensitivity here is in-scope for Module 24
- **NOI** = revenue − tax − opex; **cap rate** = NOI / ZHVI; **cash flow** = NOI − annual mortgage; **cash-on-cash ROI** = cash flow / down payment; **DSCR** = NOI / annual mortgage

**The headline**

![Cash-on-cash ranking](images/cash_on_cash_ranking.png)

At today's 7.22% mortgage rate, **only 5 of 172 analyzed VT towns produce positive cash-on-cash ROI** under this pro-forma, and only one (Troy) clears the 1.25 DSCR hurdle lenders typically require for investment property. The top 5:

| Rank | Town | ZHVI | Annual revenue | Cap rate | Cash-on-cash | DSCR | Local-option rooms tax |
|---|---|---|---|---|---|---|---|
| 1 | Troy | $302K | $34,757 | 7.7% | **+6.1%** | 1.19 | No |
| 2 | Whitingham | $329K | $36,808 | 7.2% | +3.4% | 1.11 | No |
| 3 | Eden | $301K | $36,668 | 7.1% | +3.0% | 1.09 | No |
| 4 | **Hancock** | **$233K** | **$29,326** | **7.1%** | **+2.7%** | **1.08** | **No** |
| 5 | Granville | $248K | $29,961 | 6.9% | +1.8% | 1.06 | No |

Hancock's full pro-forma: $233K purchase → $47K down → $29K annual revenue → $7K property tax → $6K opex → $16K NOI → $15K mortgage → **$1,252 annual cash flow on a $47K down payment = 2.7% cash-on-cash**. Modest in absolute terms, but it is the only ski-adjacent town in the top 5 (the other four cash-flowing towns are rural non-ski towns with lower gross yields and lower total return potential).

**The story shift**

Phase 2a's "Hancock has the #1 gross yield in Vermont" is still true. Phase 2c reveals **why that matters**: once you honestly account for today's mortgage cost, most of Vermont's high-gross-yield towns actually lose money every year. Ludlow (Okemo ski town) has a 5.8% cap rate but **−3.6% cash-on-cash** because its $580K home price means the mortgage ($37.9K/yr) swamps the NOI ($33.7K/yr). The bar is not "find a high-yield town" — it is **"find a town where revenue × cap rate exceeds the current debt-service cost on today's price,"** and that is a very short list right now.

For a buyer with an existing low-rate mortgage, or paying cash, or operating well above the median occupancy, the picture is more favorable than this pro-forma — these assumptions are the honest baseline for a cold buyer purchasing at market today.

## Repository structure
```
├── README.md                      (this file)
├── pyproject.toml                 (installable `coldhollow` package)
├── requirements.txt
├── coldhollow/                    (importable package)
│   ├── __init__.py
│   ├── data.py                    (loaders: panel, ZHVI, OSM, FRED, VT tax, pro-forma)
│   ├── features.py                (season bin, log transforms, housing-stock merge)
│   ├── models.py                  (Ridge pipeline, grid-search, metrics reporter)
│   └── ensembles.py               (RandomForest, GradientBoosting, leave-one-county-out)
├── notebooks/
│   ├── capstone_eda.ipynb         (Module 20.1 EDA + baseline Ridge)
│   └── module_24_ensembles.ipynb  (Module 24: RF / GBM vs Ridge, geographic holdout)
├── scripts/
│   ├── fetch_zillow.py            (Phase 2a: Zillow ZHVI+ZORI download + VT filter)
│   ├── fetch_osm.py               (Phase 2b: Overpass API + per-town feature engineering)
│   └── fetch_operating_costs.py   (Phase 2c: FRED mortgage + VT property tax + VT rooms tax)
├── data/
│   ├── raw/                       (VHFA .twbx, Zillow raw CSVs, OSM JSON, VT tax XLSX — bulky CSVs gitignored)
│   └── clean/                     (CSVs the loaders read)
├── images/                        (PNGs the notebooks write, referenced above)
├── docs/                          (strategic docs — open-core plan etc.)
└── archive/
    └── module_11/                 (prior used-car project, kept for reference)
```

## How to reproduce
```bash
pip install -e .                           # installs the `coldhollow` package
pip install -r requirements.txt            # notebook/plotting extras

jupyter notebook notebooks/capstone_eda.ipynb
jupyter notebook notebooks/module_24_ensembles.ipynb
```
The notebooks read only files from `data/clean/`, so the Tableau workbook does not need to be redownloaded. If `data/clean/` is empty, re-extract from `data/raw/str_snapshot.twbx` using the `tableauhyperapi` package (one-time setup, documented at the top of the Module 20.1 notebook).

The Module 24 notebook is intentionally thin — the models live in `coldhollow/`, and the notebook is six API calls, four plots, and the narrative:

```python
import coldhollow as ch

df = ch.features.build_training_frame()
X_train, X_test, y_train, y_test = ch.models.split_xy(df)
baseline_table, _ = ch.models.baseline_table(X_train, X_test, y_train, y_test)
ensemble_table, fitted = ch.ensembles.compare_ensembles(X_train, X_test, y_train, y_test)
loco = ch.ensembles.leave_one_county_out(df, ch.ensembles.random_forest_pipeline, n_splits=5)
```
