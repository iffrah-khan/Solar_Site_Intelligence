# Data collection report — NASA POWER monthly irradiance

**Collected:** 2026-11-15T11:42:15Z
**Study area:** Pakistan, clipped to cell centres inside the saved national boundary.
**What this file is:** counts from the files written by `src/solar_site/collect_nasa_power_monthly.py`. It is not a 0.1° screening grid, and it is not an elevation, land-cover, or road layer.

## Result

| Quantity | Count |
| --- | ---: |
| Unique NASA POWER cells inside Pakistan | 84 |
| Months in the published common period | 511 |
| Monthly observations (`solar_monthly.csv`) | 42924 |
| API cell centres outside the boundary, excluded | 186 |
| Duplicate cell-month rows in the published file | 0 |
| Missing solar values inside the published period | 0 |

The 42924 monthly rows are repeated observations of 84 coarse cells. They are not 42924 candidate sites.

Published period: **1984-01-01** through **2026-07-01**.
Observed value range: **1.1436** to **8.8666** kW-hr/m^2/day.
Cell-centre bounds: latitude 24.5 to 36.5, longitude 61.5 to 76.5.

## Endpoint and request

| Item | Value |
| --- | --- |
| Service | NASA POWER Monthly and Annual API |
| Endpoint | `https://power.larc.nasa.gov/api/temporal/monthly/regional` |
| Community | `RE` |
| Parameter | `ALLSKY_SFC_SW_DWN` |
| Long name | All Sky Surface Shortwave Downward Irradiance |
| Format | JSON FeatureCollection, saved without editing |
| API version returned | v2.10.0 |
| Credentials | None. The public API accepted the requests without a key. |

Regional calls are limited to one parameter. A 10° by 10° box is the request size used here, because a test request of that size returned 100 native cells. Pakistan does not fit in one such box, so the boundary extent was split into abutting integer-degree tiles. The API includes a cell when `min <= centre < max`, so shared edges are not requested twice.

Time windows, chosen so each saved response carries one source label:

- 1984–2000
- 2001–2026

API messages: None.

| Raw response | HTTP | Features | Reused file | Sources in header |
| --- | ---: | ---: | --- | --- |
| `monthly_ALLSKY_SFC_SW_DWN_lat23-33_lon60-70_1984-2000.json` | 200 | 100 | True | ['SRB'] |
| `monthly_ALLSKY_SFC_SW_DWN_lat23-33_lon60-70_2001-2026.json` | 200 | 100 | True | ['SYN1DEG'] |
| `monthly_ALLSKY_SFC_SW_DWN_lat23-33_lon70-78_1984-2000.json` | 200 | 80 | True | ['SRB'] |
| `monthly_ALLSKY_SFC_SW_DWN_lat23-33_lon70-78_2001-2026.json` | 200 | 80 | True | ['SYN1DEG'] |
| `monthly_ALLSKY_SFC_SW_DWN_lat33-38_lon60-70_1984-2000.json` | 200 | 50 | True | ['SRB'] |
| `monthly_ALLSKY_SFC_SW_DWN_lat33-38_lon60-70_2001-2026.json` | 200 | 50 | True | ['SYN1DEG'] |
| `monthly_ALLSKY_SFC_SW_DWN_lat33-38_lon70-78_1984-2000.json` | 200 | 40 | True | ['SRB'] |
| `monthly_ALLSKY_SFC_SW_DWN_lat33-38_lon70-78_2001-2026.json` | 200 | 40 | True | ['SYN1DEG'] |

Raw responses: `data/raw/nasa_power/monthly/`. The Phase 1 climatology sample was not overwritten.

## Grid

The cell centres are the coordinates returned by the API. Neighbouring in-country centres are 1 degree apart in latitude and 1 degree apart in longitude. That is the native solar spacing for this parameter. No 0.1° lattice was created, and no irradiance value was interpolated or copied onto a finer cell.

A `True` value in the reused column means this run read a JSON file already saved in `data/raw/nasa_power/monthly/` instead of calling the API again. Those files are the unmodified regional responses from this collection. They are not the Phase 1 climatology sample.

## Boundary

| Item | Value |
| --- | --- |
| Source | geoBoundaries gbOpen Pakistan ADM0 |
| Name | Pakistan |
| Boundary ID | PAK-ADM0-80972501 |
| Boundary year represented | 2017 |
| Source named by geoBoundaries | OpenStreetMap, Wambacher |
| License | Open Data Commons Open Database License 1.0 |
| Build date | Dec 12, 2023 |
| Metadata | `data/raw/boundaries/geoboundaries_PAK_ADM0_metadata.json` |
| Geometry | `data/raw/boundaries/geoboundaries_PAK_ADM0.geojson` (2676167 bytes, SHA-256 `0caf6e9e0153e3fe482b9c6ed0aa745bdea9b282423bb9b2ca6ce905e09439d8`) |
| Vertices | 86591 |
| Geometry bbox | latitude 23.8047 to 37.0841, longitude 60.8729 to 77.1204 |

A cell is kept only when its API centre is inside this polygon, including islands and excluding holes. Cells that overlap the border but whose centre is outside are excluded. The outline follows this 2017 OpenStreetMap-derived boundary, including whichever disputed edges that file draws. It is a screening outline, not a legal determination.

The Geofabrik file `data/raw/osm/pakistan.poly` was not used. The project already records that file as an extract outline rather than the analysis boundary.

## Columns

### `data/processed/solar_monthly.csv`

One row is one native POWER cell for one calendar month.

| Column | Meaning |
| --- | --- |
| `power_cell_id` | Stable id `PWR_<latitude>_<longitude>` from the API centre |
| `latitude`, `longitude` | API cell centre, decimal degrees, WGS84 |
| `date` | First day of the month, `YYYY-MM-01`. This labels the monthly mean. It is not a daily observation |
| `year`, `month` | Calendar year and month of that mean |
| `allsky_sfc_sw_dwn` | Monthly mean all-sky surface shortwave downward irradiance |
| `units` | Copied from the response: `kW-hr/m^2/day` |
| `parameter` | `ALLSKY_SFC_SW_DWN` |
| `long_name` | Copied from the response |
| `sources` | Source list on the response that contained the month |
| `time_standard` | Copied from the response header |
| `api_name`, `api_version` | Copied from the response header |
| `community` | `RE` |

### `data/processed/power_cell_inventory.csv`

One row is one unique cell. Monthly values are not repeated here.

| Column | Meaning |
| --- | --- |
| `power_cell_id`, `latitude`, `longitude` | Same identity as the monthly file |
| `api_geometry_elevation` | Third GeoJSON coordinate, stored as returned. The parameter block does not give this coordinate a unit, so none is assigned here. It is not an SRTM elevation |
| `native_grid_spacing_deg` | Spacing measured between the saved centres |
| `observation_count`, `missing_count` | Months published for the cell, and missing months inside that period |
| `start_date`, `end_date` | Common period |
| `parameter`, `units` | Same measurement as the monthly file |
| `boundary_id` | Boundary used to keep the centre |

`data/processed/locations.csv` was not created. In the project plan that name is reserved for a later 0.1° screening table. Putting these 1° cells in that file would make the coarse solar grid look like the screening inventory.

## Validation

| Check | Result |
| --- | --- |
| Monthly rows equal cells × months | True (42924 vs 42924) |
| Duplicate `(power_cell_id, year, month)` | 0 |
| Duplicate inventory ids | 0 |
| Missing values inside the published period | 0 |
| Centres inside the boundary | failures: 0 |
| Units | kW-hr/m^2/day |
| Spacing is 1° in both axes | True |
| Values ≤ 0 or > 15 kW-hr/m^2/day | 0 |
| HTTP errors | 0 |
| Identical overlapping observations collapsed | 0 |

Fill value in the responses: `-999`. Annual keys (`YYYY13`) are in the raw JSON and are not rows in the monthly table.

Months requested but left out of the published period, because they were not populated for every in-country cell: none.

Validation detail: `data/processed/nasa_power_monthly_validation.json`.

## Limitations

- The solar measurement lives on about a 1° cell. A location inside that cell does not have its own irradiance measurement in this table.
- The series changes archive at January 2001. Responses for 1984–2000 name `SRB`. Responses for 2001–2026 name `SYN1DEG`. The two archives are both `ALLSKY_SFC_SW_DWN`, but they are not one instrument record.
- The 2001–2026 response header records an end date of 20261130, while the monthly keys in those files stop at 202607. The regional bodies contained no `-999` monthly values, so the months named by the header but absent from the series were not invented.
- NASA can revise the most recent months. This file keeps the values returned on the collection date.
- The boundary year is 2017. Coastline, islands, and disputed edges are those of the geoBoundaries file.
- A 1° cell whose centre is inside Pakistan still covers ground outside the border, and the reverse is also true.
- No SRTM, WorldCover, or OSM road geometries were collected for this table.
- This inventory is the native POWER location list. It is not the 2,000-location screening grid described in `PROJECT_CONTEXT.md`.

## Attribution

NASA POWER referencing guidance (https://power.larc.nasa.gov/docs/referencing/), retrieved with these data:

> The data was obtained from National Aeronautics and Space Administration (NASA) Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project funded through the NASA Earth Science Division.

Service: POWER Monthly and Annual API, version v2.10.0. Accessed 2026-11-15T11:42:15Z. Parameter `ALLSKY_SFC_SW_DWN`, community `RE`.

Boundary: geoBoundaries, PAK-ADM0-80972501, © geoBoundaries and the named source data. License: Open Data Commons Open Database License 1.0. Source: OpenStreetMap, Wambacher. OpenStreetMap contributors retain the ODbL attribution on the boundary geometry.

## Reproduction

```text
.venv\Scripts\python.exe src\solar_site\collect_nasa_power_monthly.py
```

The script reads raw files that are already present and does not replace `data/raw/nasa_power/power_climatology_regional_sample.json`.
