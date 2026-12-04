# Machine-learning methodology (Phase 10A)

This is a design for predicting NASA POWER monthly irradiance. It is not an implementation. No model is trained here. `data/processed/solar_monthly.csv` and `data/processed/power_cell_inventory.csv` are not modified. MCDA scores are not a modelling target. The Streamlit dashboard is not changed.

The course requires at least two predictive models, MAE, RMSE, and R², plus MSE so the IDS rubric and the project brief are both covered. The submitted proposal still ties question 5 to a “suitability task.” The working wording, recorded in `PROJECT_CONTEXT.md` on 14 November 2026, is that the regressors predict `ALLSKY_SFC_SW_DWN` on native POWER cells. That split has not been separately approved by the instructor. This document does not claim instructor approval and does not change the proposal.

---

## 1. Prediction objective

**Task.** Supervised regression of the monthly mean all-sky surface shortwave downward irradiance on native NASA POWER solar cells in Pakistan.

**Target.** `allsky_sfc_sw_dwn` in `data/processed/solar_monthly.csv`. POWER parameter `ALLSKY_SFC_SW_DWN`, community `RE`, units copied from the API: `kW-hr/m^2/day` (written kWh/m²/day in prose). One row is one 1° cell in one calendar month. The value is a monthly mean, not a daily measurement and not a plant yield.

**Who it is for.** The project team and the course evaluation. The model is a check on whether latitude, longitude, and calendar month can reconstruct POWER’s monthly field among 84 native cells. Elevation is an E6 sensitivity only. It is not part of the primary feature set.

**What a prediction means.** A number on the POWER 1° grid, in the same units as the target, for a cell-month. If the model is later applied to a held-out POWER centre, the output is still a 1° monthly mean. It is not a 5 km irradiance, not a forecast of next month’s weather, and not an MCDA suitability class.

**What the model will not do.**

- It will not predict `mcda_score_w0` or High / Medium / Low. Those are a separate screening index (`docs/MCDA_METHODOLOGY.md`). Training on that index would recover the formula, not a measurement.
- It will not downscale POWER onto the 32,712 five-kilometre candidates. Those candidates inherit the parent-cell complete-year mean. About 220–460 candidates share one parent. They are not independent solar observations.
- It will not produce an operational weather forecast. The collected table has no MERRA-2 meteorology, no cloud field, and no other radiation components. Calendar and location can reconstruct a seasonal-spatial climatology. They cannot see next month’s monsoon anomaly except as residual error.

**Why this is not assumed to be forecasting.** A forecast needs a time-varying driver or a lag of the target. Lags of `allsky_sfc_sw_dwn` would turn the model into persistence or seasonal persistence, which is a baseline, not a spatial radiation model. No meteorological predictors exist in the current files. The defensible primary task is **spatial-seasonal reconstruction** of the POWER monthly field, with a chronological experiment as a **shift diagnostic**, not as a claim that the project has built a forecast system.

---

## 2. Data actually inspected

Read-only inspection of the published tables. No new dataset was written.

### 2.1 Modelling table — `data/processed/solar_monthly.csv`

| Column | Type in file | Role |
|---|---|---|
| `power_cell_id` | text, `PWR_<lat>_<lon>` | Spatial group id. 84 unique values |
| `latitude`, `longitude` | float, WGS84 cell centre | Location features. Native 1° centres |
| `date` | `YYYY-MM-01` | Month label. Not a daily stamp |
| `year`, `month` | integer | Calendar. `month` is 1–12 |
| `allsky_sfc_sw_dwn` | float | **Target** |
| `units` | text | `kW-hr/m^2/day` |
| `parameter` | text | `ALLSKY_SFC_SW_DWN` |
| `long_name` | text | Metadata only |
| `sources` | text | `SRB` or `SYN1DEG`. Archive label, not a physical driver |
| `time_standard`, `api_name`, `api_version`, `community` | text | Metadata. Constant in this file (`LST`, POWER Monthly and Annual API, v2.10.0, `RE`) |

Rows: **42,924**. Cells: **84**. Months per cell: **511**. Period: January 1984–July 2026. Duplicate `(power_cell_id, year, month)`: 0. Missing target: 0. Fill value `-999` is not present in the published monthly table.

### 2.2 Cell inventory — `data/processed/power_cell_inventory.csv`

84 rows, one per native cell. `observation_count` is 511 and `missing_count` is 0 for every cell. `api_geometry_elevation` is filled for all 84 (range 6.15–4820.03). POWER’s parameter block does not give this coordinate a unit. It is **not** an SRTM elevation. `native_grid_spacing_deg` is 1. Boundary id: `PAK-ADM0-80972501`.

### 2.3 Target distribution (all 42,924 rows)

| Statistic | kWh/m²/day |
|---|---:|
| Mean | 5.435 |
| Median | 5.628 |
| Sample SD | 1.404 |
| Minimum | 1.144 |
| Maximum | 8.867 |

Complete years 1984–2025 only (42,336 rows): mean 5.432, SD 1.405, same min and max. The monthly panel is wide because of the seasonal cycle. The 84 complete-year **cell means** have SD 0.438 and range 4.279–6.119. Those cell means are the MCDA solar inputs. They are not the ML target; the ML target is the monthly series.

Seasonal cycle on complete years (mean of cell-months): May 7.079, June 7.066, December 3.429, January 3.602. Month explains most of the monthly variance. After subtracting the national month mean, residual variance is about 0.41 versus total 1.97. After subtracting both a month mean and a cell mean, residual variance is about 0.22. A climatology baseline will be strong. ML has to beat that, not beat a naive guess of the global mean.

### 2.4 Source periods

| Label | Years | Rows | Mean | SD | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| SRB | 1984–2000 | 17,136 | 5.456 | 1.385 | 1.187 | 8.730 |
| SYN1DEG | 2001–2026 | 25,788 | 5.421 | 1.417 | 1.144 | 8.867 |
| SYN1DEG complete years 2001–2025 | 2001–2025 | 25,200 | 5.416 | — | — | — |

The January–July mean is 5.784 under SRB and 5.785 under SYN1DEG. The 0.04 difference in all-month complete-year means is small next to the seasonal range of about 3.7 kWh/m²/day, and it is not uniform by month (SYN1DEG minus SRB is about +0.20 in March and −0.23 in August). Pearson correlation of year with the national complete-year mean is −0.391, and that line crosses the 2001 archive change. **That correlation is not a climate trend.**

### 2.5 Incomplete 2026

2026 has months 1–7 only: 84 × 7 = 588 rows, all `SYN1DEG`. A seven-month mean is not an annual mean. January–July 2026 mean is 5.660 versus 5.788 for January–July in complete years. Including 2026 changes complete-year cell ranks for 12 of 84 cells (EDA). Primary ML metrics use complete years. 2026 is a separate diagnostic.

### 2.6 Spatial structure

Cell centres: latitude 24.5–36.5 (13 values), longitude 61.5–76.5 (16 values), 1° spacing. Neighbouring cells that share a side (134 pairs) have complete-year mean correlation **0.906**. Cell mean versus latitude −0.774; versus longitude −0.860; versus `api_geometry_elevation` −0.420. Latitude and longitude of the 84 centres are themselves correlated (r = 0.701), and elevation with latitude is 0.699. Northeastern cells are higher, farther north, and farther east at once. Latitude, longitude, and elevation are not three independent experiments.

### 2.7 Temporal structure

Mean lag-1 autocorrelation of the monthly series, averaged across cells: **0.80** (range 0.69–0.84). Mean lag-12: **0.95** (range 0.93–0.97). Adjacent months of the same cell, and the same calendar month in consecutive years, are almost the same observation for a random split.

### 2.8 What is not in the solar table

No MERRA-2 temperature, humidity, wind, or cloud. No clear-sky or diffuse radiation. No SRTM slope, WorldCover class, or OSM distance. Those layers exist elsewhere for MCDA. They are not causes of a 1° satellite/reanalysis irradiance field and are not proposed as primary ML features.

`scikit-learn` is not in `requirements.txt` and is not installed in `.venv`. Phase 10B needs an approved install before any fit. This design does not install it.

---

## 3. Proposed feature set

Join `api_geometry_elevation` from the inventory onto monthly rows by `power_cell_id`. That join does not create a new processed source table in this phase. Implementation may keep it in memory.

### 3.1 Primary features

| Feature | Source | Why it is useful | Limits |
|---|---|---|---|
| `latitude` | monthly table | South–north resource gradient (cell-mean r = −0.774) | 13 distinct values. Not a 5 km coordinate |
| `longitude` | monthly table | West–east gradient (cell-mean r = −0.860) | 16 distinct values. Confounded with latitude |
| `month_sin`, `month_cos` | `sin(2π month/12)`, `cos(2π month/12)` | Encodes the seasonal cycle without treating December and January as far apart | Harmonics of a climatology, not weather. Linear models need this; trees can also use raw `month` |
| `month` | monthly table | Ordered split point for trees | Integer 1–12 makes Dec/Jan distant. Do not use as a linear numeric trend |

Trees may receive both the cyclic pair and `month`. Linear regression uses the cyclic pair, not raw `month` as a straight line.

### 3.2 Optional static feature (sensitivity, not required for the first fit)

| Feature | Source | Why it is useful | Limits |
|---|---|---|---|
| `api_geometry_elevation` | inventory | Correlates with cell-mean irradiance (r = −0.420). Allowed in `PROJECT_CONTEXT.md` as a regression feature | Unit not stated by POWER. Not SRTM. Tracks latitude (r = 0.699). Including it can look like “elevation matters” when it is mostly the northern mountains |

The primary feature set stays latitude, longitude, `month_sin`, and `month_cos`. `api_geometry_elevation` is an optional E6 sensitivity on the 66 E1 cells only. Report its measured effect in a separate table. Do not add it to the primary feature set, drop another feature because of it, or change model settings because of it. Do not use E2 to interpret E6.

### 3.3 Explicitly excluded

| Candidate | Reason |
|---|---|
| `allsky_sfc_sw_dwn` lags, rolling means, or neighbouring-cell irradiance | Target leakage. Lag-12 correlation 0.95. Neighbour cell-mean correlation 0.91 |
| Other POWER radiation fluxes | Not in the file. Would be a restatement of the target if collected |
| `year` as a numeric predictor in the reported model | Would fit the SRB/SYN1DEG join and any slow drift as if it were a climate slope |
| `sources` as a primary predictor | Archive dummy. Not known for a true unseen period. Allowed only in a named sensitivity |
| `power_cell_id` one-hot | Identity of the location. Useless for unseen cells. In a chronological split it is a cell climatology, which is a baseline, not a tree feature |
| MCDA scores, ranks, categories | Circular. Separate task |
| WorldCover fractions, OSM distances, 5 km slope | Wrong spatial support for a 1° radiation target; they did not generate the POWER value |
| 5 km candidate rows | Pseudo-replication. 220–460 screening cells share one solar parent |
| 2026 as if it were a complete year | Seven months only |

No missing-value imputation is required on the published monthly target or on the 84 elevation coordinates.

---

## 4. Validation

The modelling unit people will miscount is the row. The independent spatial unit is the **cell**. Effective n for “places” is 84, not 42,924.

Draw the locked E2 hold-out **first**: 18 cells, `random_state=42`, remaining 66 for E1. Report how many of the 18 fall in each latitude band. Do not redraw after seeing errors. Those 18 cells take no part in hyperparameter choices, feature-inclusion choices, or model ranking.

### 4.1 Why a naive random row split is too optimistic

A random 80/20 draw of rows puts January of a cell in train and February of the same cell in test (lag-1 r ≈ 0.80), and January 2010 in train with January 2011 in test (lag-12 r ≈ 0.95). Trees can memorise the cell’s seasonal curve from other months of that cell. Reported R² would describe interpolation inside already-seen cells, not reconstruction at new POWER centres. That split is a **negative control** only, to show the inflation, not a result to quote as performance.

### 4.2 Grouped 6-fold by `power_cell_id` (headline: held-out-cell evaluation)

Hold out **entire `power_cell_id` groups**. Every complete-year month of a held-out cell stays in that fold’s test set. This is the working rule in `PROJECT_CONTEXT.md` section 6.

**What it is.** Held-out-cell evaluation **inside this national 1° grid**. A test cell’s own 504 complete-year months are unseen, but a neighbouring centre can sit in the training set. Adjacent cell means correlate at 0.91, so this is not a test of skill far from the training locations. It asks: can the model reconstruct an unsampled POWER centre when similar neighbours may still be in train?

**How.** Grouped 6-fold on the **66** E1 cells (11 cells per fold), seed 42. Each of those 66 cells appears in exactly one test fold. Do not include the 18 E2 cells in these folds.

**What it does not measure.** Performance outside Pakistan, on a finer grid, in a different POWER product, or in a region with no nearby training cell. It is not regional extrapolation.

### 4.3 Geographic bands (harder regional-transfer test)

The earlier write-up listed observed centre ranges as 24.5–27.5, 28.5–31.5, and 32.5–36.5. Those intervals look gappy between 27.5 and 28.5, and between 31.5 and 32.5. No POWER centre in this inventory falls in those 1° gaps: the 84 centres use only latitudes `{24.5, 25.5, …, 36.5}`. Membership is now a partition of the real line, matching `latitude_band()` in `src/solar_site/power_analysis.py`, so every cell maps to exactly one band.

Rule, applied to the cell-centre latitude:

| Band | Membership rule | Centre latitudes present | Cells |
|---|---|---|---:|
| South | `latitude <= 27.5` | 24.5, 25.5, 26.5, 27.5 | 27 |
| Central | `27.5 < latitude <= 31.5` | 28.5, 29.5, 30.5, 31.5 | 35 |
| North | `latitude > 31.5` | 32.5, 33.5, 34.5, 35.5, 36.5 | 22 |
| **Total** | exhaustive, mutually exclusive | 13 distinct latitudes | **84** |

Per-latitude counts: 24.5 (4), 25.5 (8), 26.5 (8), 27.5 (7), 28.5 (10), 29.5 (10), 30.5 (8), 31.5 (7), 32.5 (6), 33.5 (4), 34.5 (3), 35.5 (5), 36.5 (4). 4+8+8+7 = 27; 10+10+8+7 = 35; 6+4+3+5+4 = 22.

The band labels are not provinces. They are a grouping of native POWER centres.

**What E3 measures.** A regional holdout/transfer stress test. Train on two bands, test on the third, and rotate (three runs). The test band’s cells have no training cell from that latitude class. Neighbours can still sit on the band edge (27.5 next to 28.5; 31.5 next to 32.5).

Holding out **South** or **North** tests outer-band spatial extrapolation: the held-out centres lie beyond the training latitudes. Holding out **Central** tests interpolation across an omitted interior region, not strict extrapolation: training cells remain on both sides of the gap. If the north rotation fails while grouped 6-fold looks good, the model is relying on nearby similar cells, not transferring across Pakistan’s mountain/plain contrast.

E3 keeps this 84-cell stress-test design. It is not the selection split. E3 results must not influence feature selection, hyperparameter changes, model selection, or any other decision used to produce the final E2 evaluation. The E2 hold-out stays untouched for that evaluation. Latitude boundaries and the train-two / test-one procedure are unchanged.

**What it does not measure.** Skill at an arbitrary unsampled point inside a trained band, or skill outside Pakistan.

### 4.4 Optional contiguous longitude-block diagnostic

A second contiguous cut is possible on the same 84 centres without new data. Pre-declared from the inventory:

| Block | Membership rule | Cells |
|---|---|---:|
| West | `longitude <= 68.5` | 38 |
| East | `longitude > 68.5` | 46 |
| **Total** | exhaustive, mutually exclusive | **84** |

The cut is the longitude threshold nearest a balanced split that still keeps both sides well above 15 cells (38 / 46). Train west, test east; then reverse.

**What it measures.** East–west regional transfer. Cells along 68.5°E and 69.5°E remain neighbours, so it is not a buffer-separated block.

**Why it stays optional.** The Pakistan lattice is irregular. West is more of the high-resource southwest; east mixes plains and the northern mountains. The split can confound longitude with elevation and latitude. It is a diagnostic, not a third headline number, and it is not used to tune models. Skip it only if a later inventory change would drop a side below 15 cells; the current inventory does not.

Do not invent further polygons or equal-area clusters in 10A.

### 4.5 Chronological validation (required diagnostic)

Same 84 cells in train and test; cut on time. Primary metrics still use complete years only.

Proposed cuts:

1. Train 1984–2000 (`sources=SRB`), test 2001–2025 (`sources=SYN1DEG`, complete years). This is **combined archive-and-period transfer**. The training window is a different product and an earlier calendar period. A change in MAE cannot be attributed to the SRB/SYN1DEG join alone, and cannot be attributed to “later climate” alone. The two effects are not separable with this split.
2. Train 1984–2015, test 2016–2025. Train mixes archives; test is SYN1DEG only. Still a period transfer, not a pure archive test.
3. Optional: train 2001–2015, test 2016–2025, both SYN1DEG. Closer to period-only stability inside one archive.

**What it measures.** Whether the fitted season-space map remains usable in a later window, including across the 2001 join when cut 1 is used. Residual plots versus year, with a line at 2001, are descriptive. A step at 2001 is consistent with an archive change, a period change, or both. It is not, by itself, climate change, and it is not isolated archive error.

**What it does not measure.** Skill at unseen locations. Cell identity is in both sides, so even a month-mean-per-cell climatology will look strong. That is expected and must be compared with E1/E3, not quoted as spatial skill.

### 4.6 Why both space and time splits are needed

| Experiment | Hidden structure | Question |
|---|---|---|
| E1 grouped 6-fold | Cell identity; neighbours may remain in train | Held-out-cell reconstruction inside this national grid |
| E3 latitude bands | A whole latitude class | Regional holdout/transfer. South or North: outer-band extrapolation. Central: interpolation across an omitted interior |
| Optional longitude block | A contiguous east or west set | Regional transfer east–west, with the limits in §4.4 |
| E4 chronological / archive | Time and, in cut 1, archive together | Combined period-and-archive transfer; not spatial skill |
| E0 random row split | Neither | How much does leakage inflate the metrics? |

Headline numbers are **E1 monthly and E1 cell-mean diagnostics**. E3 is the harder regional holdout/transfer stress test and does not feed E2. E4 is labelled as shift diagnostics. No claim of “generalisation to unseen locations” is allowed from E4. No claim of “climate forecast skill” is allowed from E1 or E3. No claim of isolated archive-only error is allowed from E4 cut 1.

### 4.7 Cell-mean diagnostic (not a second dataset)

Monthly MAE can look strong because the model has learned that May is sunnier than December. The cell-mean diagnostic asks whether the **level** of a held-out cell is right, after averaging away the seasonal cycle. It is computed from the same monthly predictions. It is not an independent sample of 84 new observations.

**Shared matching rule.** For a held-out cell C, let S_C be the complete-year rows of C that were actually scored (year 1984–2025, all twelve months; 2026 excluded). Let y_t and ŷ_t be observed and predicted values on S_C.

```
observed_cell_mean_C  = mean(y_t for t in S_C)
predicted_cell_mean_C = mean(ŷ_t for t in S_C)
```

The two means use **exactly the same months and years**. Do not compare a complete-year observed mean to a prediction average that dropped months, and do not fill 2026 into either side.

Then MAE, MSE, RMSE, and R² are computed on the pairs `(observed_cell_mean_C, predicted_cell_mean_C)` across held-out cells. Those four numbers are **cell-mean diagnostics**. They use the same four formulas as the monthly metrics, on a different unit of comparison.

**E1.** Each of the 66 E1 cells appears in exactly one test fold, so there are 66 matched pairs from out-of-fold predictions. Report the four metrics on those 66 pairs, in addition to the monthly metrics in §6. Do not pool in the 18 E2 cells here.

**E2.** Retrain on the 66 with frozen settings. Score the 18 locked cells. For each of those 18, form S_C from that cell’s complete-year test rows (the same 504 months if the cell is complete, which all 84 are for 1984–2025). Compare 18 matched predicted and observed cell means. Do not mix E1’s 66 pairs into the E2 cell-mean table.

Within a cell, S_C still has serially correlated months. Averaging them to one number reduces that, but the 66 (or 18) pairs are still spatially dependent. Do not treat them as independent sites, and do not compute p-values that assume independent rows. At least one plot of monthly residuals against lag for a held-out cell remains required.

---

## 5. Models and baselines

Planned estimators, all sklearn regressors after an approved install. **Default: pre-declared hyperparameters. No search on outer test cells, and no search on E2.**

Nested tuning is not the first 10B path. With 66 training cells, an inner grid on `max_depth` and `min_samples_leaf` would retune six times on overlapping subsets of about 55 cells. That is a lot of selection noise for four geographic features. Pre-declared settings keep E1 comparable across models and leave E2 untouched.

| Model | Role | Pre-declared settings |
|---|---|---|
| Linear Regression | Parametric baseline | No regularisation. Primary features: lat, lon, month_sin, month_cos. Elevation is E6 only |
| Decision Tree Regressor | Single tree, as in the proposal | `random_state=42`, `max_depth=8`, `min_samples_leaf=20` |
| Random Forest Regressor | Bagged trees, as in the proposal | `random_state=42`, `n_estimators=200`, `max_depth=None`, `min_samples_leaf=5`, `n_jobs=1` |

Random Forest is not assumed to win. If the linear model or the tree matches it on E1, that result stands. A forest that wins only on the random row split has not shown spatial skill.

### 5.1 Nested validation (only if tuning is later approved)

If a small grid is approved after all, it must be nested so that each outer test set stays untouched:

1. Lock E2 (18 cells) and do not use it in any inner or outer decision.
2. Outer split: GroupKFold, 6 folds, on the 66 E1 cells.
3. For outer fold k, the outer test cells are held out completely.
4. Inner split: GroupKFold, 5 folds, **only** on the outer training cells of fold k, still grouped by `power_cell_id`.
5. Choose hyperparameters by inner-fold mean MAE.
6. Refit the chosen settings on all outer training cells of fold k.
7. Score the outer test cells of fold k once.
8. After all outer folds, freeze one setting (for example the mode of the six inner winners, or a pre-declared compromise stated before looking at E2) using only outer-train information. Retrain on the 66. Score E2 once.

Do not tune against outer test MAE, E2, E3, or E4. If this protocol is not used, the pre-declared table above is the design.

### 5.2 Non-ML baselines (required)

These are the tests of whether ML adds value.

| Baseline | How | Fair under |
|---|---|---|
| B0 Global mean | Train-set mean of the target | All splits |
| B1 National month climatology | Mean target by `month` on the train set | All splits. Strong because season dominates variance |
| B2 Linear month harmonics + lat + lon | Same as Linear Regression; listed so a “climatology plane” is named even if sklearn linear is the implementation | All splits |
| B3 Cell-month climatology | Mean by (`power_cell_id`, `month`) on train | Chronological only. Impossible for a cell that was never trained. If this is near the error floor (~0.22 residual variance), trees have little left to explain in time |
| B4 Persistence | Previous month of the same cell | Chronological only. Not defined at the start of the test window without using train’s last month; if used, document that one-step rule. Not a spatial method |

**Success criterion for “ML adds value.”** On E1 grouped 6-fold, Random Forest or Decision Tree MAE is **clearly lower** than B1 and B2, not merely lower than B0. A 0.01 kWh/m²/day MAE gap is not a practical win on a field whose seasonal amplitude is ~3.7. State gaps in the original units. Use E1, not E2, for that comparison. E2 is a locked confirmation after the comparison is written.

---

## 6. Metrics

Computed in original units, kWh/m²/day. No target scaling for the reported numbers. If a scaler is used inside a pipeline, invert it before scoring.

| Metric | Definition | Use |
|---|---|---|
| MAE | mean \|y − ŷ\| | Typical error, same units as POWER |
| MSE | mean (y − ŷ)² | Course rubric |
| RMSE | sqrt(MSE) | Penalises large month errors (winter north, monsoon dips) |
| R² | 1 − SS_res / SS_tot on the **evaluation set** | Variance explained on that set. Do not quote training R² as the result |

Do not report only the best fold. Do not report only a pooled score.

### 6.1 E1 monthly metrics

On complete-year **cell-months** in each outer test fold:

1. Per-fold MAE, MSE, RMSE, and R² (six rows per model).
2. Mean and **sample** standard deviation of each metric across the six folds (n = 6 folds, not n = months).
3. Pooled out-of-fold metrics: concatenate the 66 cells’ test months (each cell once) and compute MAE, MSE, RMSE, and R² once on that stacked set.

Label these as **monthly** metrics. Pooled R² is not a substitute for the fold mean, because fold sizes are equal in cells (11) but the metric still hides a bad north-leaning fold.

### 6.2 E1 cell-mean diagnostics

Apply §4.7 to the 66 out-of-fold cells. Report MAE, MSE, RMSE, and R² on the 66 matched pairs. Label the table **cell-mean diagnostic (E1, 66 pairs)**. These are not monthly errors and not a new dataset.

### 6.3 E2 metrics

Monthly: MAE, MSE, RMSE, and R² on the 18 cells × 504 complete-year months. Cell-mean diagnostic: the same four metrics on the 18 matched pairs from §4.7. Label them separately. Do not average E1 and E2 into one headline number.

### 6.4 Residual analysis (required plots)

1. Predicted versus actual, monthly test points, coloured by `sources` or by latitude band.
2. Residuals versus month (box or mean ± IQR).
3. Residuals versus latitude and versus longitude.
4. Residuals versus year, with a vertical line at 2001. A step there is combined period-and-archive structure, not an isolated archive effect and not climate change.
5. Map of per-cell MAE on spatial test cells (1° squares, same support as EDA map 01).
6. Histogram of residuals, SRB versus SYN1DEG where both appear.

Look for: north-band bias, August/July monsoon misses, a step at 2001, and fan-out at high summer values.

### 6.5 Feature importance and its limits

Permutation importance uses **held-out E1 test-fold data only**. Do not compute it on training rows, and do not move cells between training and testing or change the validation splits.

For static geographic features (`latitude`, `longitude`, and `api_geometry_elevation` when E6 is scored), permute at the unique `power_cell_id` level. Every monthly row of a cell keeps the same permuted geographic value. Calendar features may be permuted row-wise inside the same test fold. The cell’s membership in that test fold does not change.

Permutation importance measures **how much this fitted model relies on a column under this validation setup**. It is not physical causation. It does not mean that a variable produces higher or lower irradiance.

Latitude, longitude, and `api_geometry_elevation` are correlated (lat–lon r = 0.701, lat–elevation r = 0.699). Permuting one of them can shift apparent importance onto the others. A high importance for longitude is compatible with Pakistan’s diagonal layout, not with a claim that “eastness causes sunlight.”

Do not use impurity importance as the reported ranking (`month` as an integer gets extra splits). Do not build a separate coefficient-analysis chapter. Linear coefficients may be printed once, in original units, as a descriptive supplement. They are not a causal decomposition. Do not use importance, or coefficients, to rewrite MCDA weights.

---

## 7. Source transition, 2026, missing values, and shifts

### 7.1 SRB / SYN1DEG

Keep every complete-year row. Do not drop 1984–2000 to make a smoother series. Do not drop 2001–2025 to avoid the join.

Rules:

1. Carry `sources` as a diagnostic column on every prediction row.
2. Publish metrics **pooled** and **stratified** by `sources` whenever the evaluation set contains both.
3. E4 cut 1 trains on SRB years and tests on SYN1DEG complete years. Report it as combined archive-and-period transfer. Do not attribute a performance change solely to the archive transition.
4. Do not fit `year` in the reported model.
5. Do not describe the −0.04 complete-year mean gap, the −0.391 year correlation, or a 2001 residual step as climate change.

A source dummy in the model is a named sensitivity only (E7), and only when that dummy is defined on both train and test. E4 cut 1 cannot use it. It must not be used to “correct” SYN1DEG to SRB in a map that is then called climatology.

### 7.2 Incomplete 2026

Primary training and primary metrics: **1984–2025**. 2026 (588 rows) is an E5 diagnostic only, using January–July, compared with January–July errors in 2016–2025, not with full-year errors. Do not annualise 2026. Do not use 2026 for model selection. Do not include 2026 in S_C for the cell-mean diagnostic. Report the 66 E1 cells and the 18 E2 cells separately, as in E5.

### 7.3 Missing values

Published monthly target has none. Inventory elevation has none. If a later optional SRTM-to-POWER join is approved and some cell lacks slope, withhold that cell from that sensitivity; do not fill slope with 0°.

### 7.4 Distribution shift

Shift is expected: archive join, incomplete 2026, and north versus south. Handle it by the splits and stratified metrics above, not by resampling the north away or by clipping the target.

---

## 8. Experiment sequence (Phase 10B, not now)

Do not run these in Phase 10A.

**Prep (read-only sources).** Load `solar_monthly.csv` and `power_cell_inventory.csv`. Restrict primary fits to `year <= 2025`. Build `month_sin` and `month_cos`. Join elevation in memory for E6 only. Write nothing back to `data/processed/`. Allowed outputs later: `outputs/ml/` and `docs/ML_RESULTS.md`.

**Lock E2 first.** 18 cells, seed 42. Remaining 66 are the E1 population. Report band counts in each set. No redraw.

**E0 Leakage control.** One random row split on the 66-cell rows only (or on all 84 if labelled as such), same features, Random Forest with the pre-declared seed. Record monthly metrics only to compare with E1. Caption: leakage upper bound. Not a model-selection result.

**E1 Spatial grouped 6-fold (headline).** 6 folds × 11 cells on the 66. Pre-declared Linear, Decision Tree, Random Forest, plus B0, B1, B2. Monthly metrics: per-fold, mean and sample SD across folds, pooled out-of-fold. Cell-mean diagnostic: 66 matched pairs. Residuals and permutation importance on these folds. No hyperparameter search. Outer test cells untouched.

**E2 Locked spatial hold-out.** Retrain on the 66 with the pre-declared settings and the primary feature set only. Score the 18 cells once. Monthly metrics and 18-pair cell-mean diagnostic. No tuning, no feature selection, no model ranking on this set. E3 and E6 do not change this fit.

**E3 Geographic band holdout/transfer.** Train on two bands, test on the third; rotate, using all 84 cells. Same frozen primary settings. South or North held out: outer-band spatial extrapolation. Central held out: interpolation across an omitted interior region, not strict extrapolation. E3 must not change features, hyperparameters, model choice, or anything else used for the final E2 evaluation.

**E3-optional.** West (`longitude <= 68.5`, 38 cells) versus east (46 cells), both directions. Diagnostic only.

**E4 Chronological / archive.** Cut 1: train 1984–2000, test 2001–2025, labelled combined archive-and-period transfer. Cut 2: train 1984–2015, test 2016–2025. Include B3 and B4. Stratify residuals at 2001 without calling the step an isolated archive effect.

**E5 2026 diagnostic.** The frozen E2 model, trained on the 66 E1 cells, is scored on 2026-01..07 and compared with the same months in 2016–2025. Report the 66 E1 cells and the 18 spatially held-out E2 cells separately. Do not annualise January–July 2026. Do not use these scores for model selection.

**E6 Elevation sensitivity.** Repeat E1 (66 cells) with `api_geometry_elevation` added, and report the measured difference from the primary feature set in its own table. Do not change the primary feature set or the pre-declared model settings because of that difference. Do not score E2 with elevation.

**E7 Source-dummy sensitivity (optional).** Repeat E1 with `sources` encoded only if both labels appear in train and test of that fold. E4 cut 1 cannot use this dummy.

Stop. No extra algorithms in the first implementation (no XGBoost, no neural nets, no spatial interpolation packages). No training on 5 km rows.

### 8.1 Tables to publish

- Feature dictionary (this document’s section 3). Primary features stay fixed. E6 is a separate comparison, not a dropped or added primary column.
- E1 monthly fold table: model × fold × MAE/MSE/RMSE/R², plus mean and sample SD across folds, plus one pooled out-of-fold row. Mark the row type as monthly.
- E1 cell-mean diagnostic table: MAE/MSE/RMSE/R² on 66 matched pairs. Mark as cell-mean diagnostic.
- E2 monthly table and E2 cell-mean diagnostic (18 pairs), labelled separately.
- E3 band-transfer table (three rotations).
- E4 table, pooled and by `sources`, captioned combined archive-and-period transfer for cut 1.
- E5 2026 January–July tables, one for the 66 E1 cells and one for the 18 E2 cells. Not annualised. Not used for model selection.
- Comparison against B1 on **E1 monthly MAE**: ΔMAE in kWh/m²/day.

### 8.2 Plots to publish

- EDA-style 1° map of test-cell MAE (E2 or E1 out-of-fold cells).
- Predicted versus actual for E2, coloured by band.
- Residual versus year with 2001 marked (combined period-and-archive, not climate).
- Residual versus month.
- Permutation importance with fold SD, captioned as model reliance under E1, not causation.
- Optional: E0 versus E1 monthly MAE bar chart labelled “row split versus grouped cells.”

### 8.3 Reproducibility

- Interpreter: `.venv\Scripts\python.exe`.
- New dependency: `scikit-learn`, version pinned after approval, compatible with Python 3.12 and numpy 2.5.4. Do not install in 10A.
- `random_state=42` on splitters, tree, and forest.
- `n_jobs=1` for bit-stability on Windows.
- Script location (proposed): `src/solar_site/ml_irradiance.py`.
- Do not modify `solar_monthly.csv`, the candidate feature table, MCDA outputs, or `dashboard.py`.
- Record sklearn, numpy, and pandas versions in the results report.
- Save predictions as `outputs/ml/predictions_e2.csv` (cell, year, month, y, yhat, model, split name), not as a replacement source table.

---

## 9. What 84 POWER cells can and cannot support

**Can support, if the spatial experiments are honest.**

- A comparison of Linear Regression, one tree, and a forest on reconstructing POWER monthly means from location and calendar inside this 84-cell set.
- A statement that season is the main monthly signal and that geography is a smaller, spatially smooth field (cell-mean SD 0.44 versus monthly SD 1.40).
- Evidence that a random row split overstates skill.
- Evidence that a later window, including the 2001 join, does or does not raise error, without isolating archive from period and without calling that climate change.
- A clear limit on using 5 km MCDA cells as if they were extra solar samples.

**Cannot support.**

- A claim that the model predicts solar resource at 5 km, 10 m, or a rooftop.
- A claim of skill at locations outside these 84 centres, outside Pakistan, or on a different satellite product.
- A claim that grouped 6-fold equals regional extrapolation. Neighbours may still be in train.
- A claim that Random Forest “understands” atmospheric physics, or that permutation importance identifies a physical cause.
- A sample-size claim of 42,924 independent sites. That is 84 series, 511 months each.
- Cross-validated performance with a standard error that treats months as independent.
- Heavy hyperparameter search: 66 E1 groups are few; a large grid will overfit the folds. That is why settings are pre-declared.
- Training a classifier of MCDA High/Medium/Low and calling it solar prediction.

If E3 (north band held out) is much worse than E1, the honest conclusion is that the 22 northern cells are a different regime and 84 points are not enough to transfer across that regime. That is a valid negative result.

---

## 10. Relation to MCDA and the dashboard

MCDA already copies each 5 km cell’s complete-year mean from its POWER parent (`docs/MCDA_IMPLEMENTATION_REPORT.md`). ML does not replace that copy. A fitted model must not be used, in this phase, to fill the 2,704 candidates whose parent is missing from the 84-cell inventory. That would be interpolation dressed as measurement, which the MCDA rules forbid.

The dashboard stays on EDA and screening until a later phase. No ML page is designed here.

---

## 11. Assumptions and limits

1. Native solar support is about 1°. Neighbouring 5 km candidates that share a parent share one true solar label.
2. Features are location and calendar, not weather. Residual monsoon-year anomalies are expected.
3. `api_geometry_elevation` is a POWER geometry coordinate, not SRTM.
4. SRB and SYN1DEG are different archives of the same parameter name. E4 cut 1 mixes that join with a calendar-period change.
5. 2026 ends in July in the file collected on 15 November 2026. NASA may revise recent months; this project keeps the collected file.
6. sklearn is required later and is not installed now.
7. No protected-area, aerosol, or transmission predictor is in scope.
8. High monthly R² can be “the model learned May is sunnier than December.” The matched cell-mean diagnostic is the spatial-level check, and it is derived from those same monthly predictions.

---

## 12. Unresolved decisions that need approval before Phase 10B

1. Confirm the objective as spatial-seasonal reconstruction of native-cell `ALLSKY_SFC_SW_DWN`, not forecasting and not MCDA prediction. The submitted proposal’s question 5 still refers to a suitability task. The instructor has not separately approved the revised wording. This methodology does not change the proposal and does not claim that approval.
2. Confirm headline validation as grouped 6-fold on the 66 E1 cells (held-out-cell evaluation inside the national grid), with E3 as an 84-cell regional holdout/transfer stress test that does not feed E2, E4 as combined period-and-archive diagnostics, and E2 as a locked 18-cell confirmation that is not used for decisions.
3. Confirm exclusion of 2026 from primary training and from cell-mean S_C.
4. Primary features are latitude, longitude, `month_sin`, and `month_cos`. `api_geometry_elevation` is E6 only. Its measured effect is reported separately and does not change the primary feature set or the E2 fit.
5. Approve installing `scikit-learn` in `.venv` (not present now). No other new packages are requested.
6. Optional later, not in the first 10B run: aggregate SRTM mean elevation and slope onto the 84 POWER cells as a replacement for `api_geometry_elevation`. That would be a new derived table. It is not created in 10A. It still would not turn the model into a 5 km solar product.
7. Optional: a source dummy as E7. Default is off.
8. Confirm pre-declared tree/forest settings in §5. Nested grouped inner folds are specified in §5.1 only if a grid is later approved; they must never see E2 or outer test cells. Default for 10B is no search.
9. Confirm the latitude-band partition in §4.3 (27 / 35 / 22) and the optional longitude cut at 68.5°E (38 / 46). Counts are from the current 84-cell inventory.

Phase 10A stops here. No composites were used as labels. No model was fitted. No source file was rewritten.
