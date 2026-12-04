# Solar Site Intelligence

Preliminary solar-resource screening for Pakistan. The project joins public solar, terrain, land-cover, and road data, ranks 5 km candidate cells with an explainable multi-criteria score, and tests whether monthly irradiance at native NASA POWER cells can be estimated at held-out locations.

This is a screening study. It is not an engineering approval, a power-generation estimate, or a forecast of future years.

## Team

- Ifrah Khan
- Ayesha Muqadas
- FAST NUCES Karachi, BS Data Science, Fall 2026
- Course: Introduction to Data Science

## Problem and objectives

NASA POWER describes surface irradiance at about 1° resolution. A 5 km planning cell is not a new solar station. The project asks which public datasets can support a first national screen, how those layers can be joined without inventing irradiance, and how well a simple model estimates monthly irradiance at native cells it did not see.

Objectives:

1. Collect and document the public inputs.
2. Keep the solar resource at the native POWER cells.
3. Build a 5 km candidate grid and attach terrain, land cover, and road proximity.
4. Score eligible cells with a transparent MCDA rule and test the weights.
5. Compare regression models under spatial and temporal holdouts.
6. Present the saved results in a dashboard.

## Data sources

| Source | Role |
|---|---|
| NASA POWER, `ALLSKY_SFC_SW_DWN` | Monthly irradiance at 84 cell centres inside Pakistan, January 1984–July 2026. 1984–2000 are labeled SRB. 2001 onward are labeled SYN1DEG. |
| NASA SRTM GL3 | Elevation and slope. Processed offline. The dashboard does not open the rasters. |
| ESA WorldCover 2021 v200 | Land-cover class proportions. |
| OpenStreetMap, via a Geofabrik extract | Distance to mapped roads. Proximity is not verified access. |
| geoBoundaries Pakistan ADM0, `PAK-ADM0-80972501` | Analysis boundary. |

Units in the prose are kWh/m²/day. The POWER source string is `kW-hr/m^2/day`.

## Technologies

Python 3.12. The dashboard uses Streamlit, pandas, Altair, Matplotlib, and PyDeck. The offline pipeline also uses NumPy, scikit-learn 1.9.1 for the saved models, plus rasterio and osmium for terrain, land cover, and roads. Those last two are not required to launch the app.

## Workflow

1. Request monthly POWER values at cell centres inside the boundary.
2. Separate complete years 1984–2025 from the partial 2026 window.
3. Derive slope from SRTM and class proportions from WorldCover.
4. Measure OSM distances to road classes.
5. Build 5 km cells in a Pakistan Albers projection (`+proj=aea +lat_1=26 +lat_2=35 +lat_0=30 +lon_0=69`, 5,000 m). Each candidate inherits its parent POWER mean.
6. Score 32,712 eligible cells. Write the other national rows to an audit file.
7. Fit irradiance models on native cells only, with grouped and temporal holdouts.
8. Read the saved tables in the Streamlit dashboard. The app does not retrain or rescore.

## MCDA summary

Four criterion scores, each on 0–1, are combined as

`W = 100 × (w_solar × solar + w_terrain × terrain + w_land × land cover + w_road × road)`.

W0 uses equal weights, 0.25 each. W1 is 0.40 / 0.25 / 0.20 / 0.15. W2 is 0.20 / 0.35 / 0.30 / 0.15. W3 is 0.25 / 0.20 / 0.20 / 0.35. High, Medium, and Low are tertiles of the saved W0 score: 10,904 cells each.

The highest saved W0 row in the dashboard comparison is candidate `C5K_-40_10`, W0 93.34, parent `PWR_30.5_66.5`, inherited complete-year solar 6.119 kWh/m²/day. Cells that share a parent share that solar value. It is not a 5 km measurement.

## ML summary

The target is monthly `ALLSKY_SFC_SW_DWN` at the 84 native cells. Features are latitude, longitude, month sine, and month cosine. Models are a global mean (B0), month climatology (B1), linear regression, a decision tree, and a random forest. E4 also includes a cell-month climatology (B3) and persistence (B4).

| Check | What it holds out | Random forest monthly MAE | RMSE | R² | Rows |
|---|---|---:|---:|---:|---:|
| E1 | Groups of cells, 6 folds, 66 cells | 0.2941 | 0.4071 | 0.9149 | 33,264 |
| E2 | 18 locked cells, scored once | 0.2779 | 0.3769 | 0.9315 | 9,072 |

E2 was not used to choose the model. In the E3 band rotations, North is the weakest random-forest transfer (MAE 0.5431). Central is an interior gap, not a strict outer-band test. South MAE is 0.3504. In both E4 time cuts, B3 beats the random forest by about 0.0001 kWh/m²/day. That gap is not a practical win. E5 is a seven-month diagnostic for 2026, not a forecast. Elevation was explored in E6 and is not in the primary model.

## Other verified findings

- 84 native cells and 42,924 monthly rows. The national complete-year mean is 5.432 kWh/m²/day.
- Highest complete-year cell: `PWR_30.5_66.5` at 6.1187. Its January–July 2026 mean is 6.3076 and is not an annual value.
- 35,666 candidate cells. 32,712 are scored. The audit file has 2,954 rows: 2,704 missing a solar parent and 250 below 1 km² inside the boundary.
- A bare-land sensitivity (`bare60`) changes 5,644 W0 values. The mean W0 change is −2.580.
- 8 scored cells are flagged incomplete terrain and stay in the primary ranking when slope is present. 8 leave that ranking only in the low-coverage exclusion.

## Limitations

- 5 km cells are not independent solar observations.
- MCDA weights and class points are screening judgments, not design standards.
- OSM distance is mapped proximity, not confirmed road access.
- Grouped folds can still train on a neighbour of a test cell.
- A high monthly R² can mean the seasonal cycle was learned.
- No result is a climate forecast, a feasibility certificate, or a plant yield.

## Run the dashboard locally

From the project root, with the existing environment:

```text
.venv\Scripts\python.exe -m streamlit run src\solar_site\dashboard.py
```

A new environment that only needs the app:

```text
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.venv\Scripts\python.exe -m streamlit run src\solar_site\dashboard.py
```

Open http://localhost:8501. The first load reads the saved tables and can take a minute.

`requirements.txt` is the fuller freeze used while building the rasters and models. Re-running terrain, land cover, roads, or training needs those extra packages and the raw files, which are not in the GitHub set. Do not retrain for the submission. The saved metrics are the results.


## Deployed dashboard

Not deployed yet. Publish only after the repository is approved.

Placeholder: `https://<app-name>.streamlit.app`
