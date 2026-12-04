# MCDA methodology (Phase 9A, revised)

This is a design for a screening score. It is not an implementation. It does not approve construction, land use, or grid connection. The national candidate table is not modified.

**Screening population.** 32,712 cells with `eligible_for_screening` true and `power_cell_in_inventory` true, from `data/processed/integration/pakistan_candidate_features.csv`. In this population every cell has a complete-year solar mean, a measured `slope_percent_below_10deg`, land-cover proportions that sum to 1, and all six road distances.

**Audit population.** Every national row that is not in those 32,712 cells is written to a separate audit table with a status and a reason. No cell is deleted from the national feature file.

**What the score is.** A 0–100 index that combines four project criteria: solar resource, terrain, land cover, and mapped-road proximity. It ranks 5 km candidate cells inside this national set.

**What the score is not.** It is not a plant yield, a land-tenure check, an engineering feasibility class, or a substitute for a 1° NASA POWER value. Machine learning stays separate. The regressors predict irradiance and must not be trained on this score.

A concise record of what changed in this revision is in `docs/MCDA_REVISION_SUMMARY.md`.

---

## 1. Universe and missing-data rules

The national table has 35,666 rows. The MCDA screening population is the 32,712-cell intersection of land-area eligibility and POWER inventory coverage. Those two filters are required inputs, not imputations.

| Status | Count | Composite | Destination |
|---|---:|---|---|
| `screened` | 32,712 | Yes, unless a required field is later found blank | Score table |
| `missing_solar_parent` | 2,704 | No | Audit table. Eligible land, POWER parent not in the 84-cell inventory. Solar stays blank. No neighbour is copied. |
| `ineligible_small_area` | 250 | No | Audit table. `included_area_km2` < 1. Includes 96 rows that also lack a POWER parent; the area rule is the primary reason. |

Inside the 32,712:

| Quality flag | Count | Composite | Rule |
|---|---:|---|---|
| Slope or solar blank | 0 | Would be withheld | Do not impute. Do not set missing slope to 0°. Do not fill missing solar from a neighbour. |
| `terrain_valid_coverage_percent` < 50 | 8 | Yes, from valid posts only | Flag `incomplete_terrain`. Copy to the audit table as well. Do not treat NoData posts as flat. |
| `terrain_valid_coverage_percent` 50–95 | 533 | Yes | Flag `low_terrain_coverage`. |
| Excluded-class fraction ≥ 0.20 | 2,086 | Yes | Flag `high_excluded_landcover`. Still ranked. See section 4. |

A withheld composite is blank, not 0 and not 100. Elevation stays out of the score.

---

## 2. Solar radiation

**Column:** `solar_mean_complete_years`  
**Units:** kWh/m²/day  
**Period:** complete years 1984–2025 (504 months). 2026 is not used.  
**Direction:** higher resource, higher score.

Among the 32,712 cells the complete-year mean runs from 4.2786 to 6.1187. There are 84 unique values, because each 5 km cell copies its native 1° POWER parent. Cells that share a parent share a solar score.

### Formula

```
solar_score = clip((solar_mean_complete_years - 4.0) / 2.0, 0, 1)
```

`clip(x, 0, 1)` means `min(1, max(0, x))`. The divisor 2.0 is `6.0 - 4.0`.

Worked values in this population: 4.2786 → 0.139, median 5.5626 → 0.781, 6.1187 → 1.000.

### Why these anchors, and what they are not

Sample min-max would map 4.2786 to 0 and 6.1187 to 1. That would label a cell at 4.28 kWh/m²/day as “no resource,” and the scale would move if the eligible set changed.

Coarse resource bands (poor / fair / good) are a better physical language, but every cell here is already above 4.0, so bands would not rank the national set.

The 4.0 and 6.0 anchors are **relative screening assumptions for this project**, not universal engineering thresholds, not panel specifications, and not a capacity-factor model. They were chosen because 4.0 kWh/m²/day is a round floor below the observed national minimum, and 6.0 kWh/m²/day sits just under the observed national maximum (6.1187 on `PWR_30.5_66.5`). Another team could pick 3.5 and 6.5; ranks would shift. The formula is written so that choice is visible.

This remains a ranking transform of a 1° climate mean. It is not local irradiance.

---

## 3. Terrain

**Direction:** a larger share of gently sloping land is treated as more suitable for ground-mounted utility-scale screening.

**Sole scored field:**

```
terrain_score = slope_percent_below_10deg / 100
```

The percentage is 0–100 of **valid** slope area. Missing slope is not in the denominator and is not scored as 0°.

### Why mean, median, and the other percentages are out of the composite

In the 32,712-cell universe these fields describe the same mountain/plain contrast:

| | mean | median | % < 5° | % < 10° | % < 15° |
|---|---:|---:|---:|---:|---:|
| mean | 1.00 | 0.99 | −0.91 | −0.97 | −0.98 |
| % < 10° | −0.97 | −0.95 | 0.96 | 1.00 | 0.97 |

Putting mean slope and a “percent below” term in the same additive score would count that contrast twice. Median slope tracks the mean (r = 0.993) and would do the same. Percent below 15° is at the ceiling for half the cells (median 100%). Percent below 5° is a stricter diagnostic, not a second criterion.

Mean slope is still useful as a warning: a mostly flat cell with a cliff can have a high mean. That warning is reported beside the score. It is not mixed into `terrain_score`.

10° is the scored threshold because it is a common GIS cutoff for ground-mounted PV. It is a screening assumption, not a grading specification. Mean, median, % < 5°, and % < 15° are diagnostic columns only.

---

## 4. Land cover

**Columns:** the eleven original ESA WorldCover 2021 v200 proportions.  
**Rule:** mixed cells stay mixed. The score is the area-weighted sum of class points. Majority class is not the score.

```
landcover_score = Σ (p_c × s_c)
```

`p_c` is the cell proportion. `s_c` is the class point below. Points are a **project judgment**, not a land-use statute. Proportions are screening indicators. They are not ownership, lease, cadastral status, or proof that the land can be used.

Bare / sparse vegetation is **not** automatically suitable.

### Class points and rationale

| Code | Class | Role | s_c | Rationale |
|---|---|---|---:|---|
| 80 | Permanent water | Excluded | 0.00 | Not a pad. Flooded or open water. |
| 90 | Herbaceous wetland | Excluded | 0.00 | Wetland ecology and flood constraint. |
| 95 | Mangrove | Excluded | 0.00 | Coastal habitat. Rare in this table. |
| 70 | Snow and ice | Excluded | 0.00 | Not a deployable surface for this screen. |
| 50 | Built-up | Excluded | 0.00 | Occupied land. Rooftop PV is outside this 5 km ground-mounted screen. |
| 10 | Tree cover | Conditional | 0.10 | Clearing tree cover for utility PV is treated as a poor land-use outcome. |
| 40 | Cropland | Conditional | 0.20 | Food and livelihood conflict. Agrivoltaics is not modelled. |
| 100 | Moss and lichen | Conditional | 0.15 | High-altitude / sensitive cover. Phase 6B notes the ESA label is not field-checked. |
| 30 | Grassland | Conditional | 0.45 | Physically more open than forest; grazing and habitat remain. |
| 20 | Shrubland | Conditional | 0.50 | Fewer competing farm uses than cropland; habitat remains. |
| 60 | Bare / sparse vegetation | Potentially compatible | 0.80 | Often the practical PV land in Pakistan (~52% of national land). **Not 1.00:** dunes, rock, military land, conservation land, and unmapped settlement can all sit in class 60. |

Example: 100% bare → 0.80. 70% bare and 30% crop → `0.70×0.80 + 0.30×0.20 = 0.62`.

### Excluded-class fraction: 10%, 20%, 50%

Define, for every screened cell:

```
excluded_class_fraction    = p_50 + p_70 + p_80 + p_90 + p_95
conditional_class_fraction = p_10 + p_20 + p_30 + p_40 + p_100
compatible_class_fraction  = p_60
```

These three sum to 1 on ranked cells (within 3e-6). They are always written. They are not a legal finding.

Counts in the 32,712-cell population, using existing proportions only (no scores were computed):

| Threshold on `excluded_class_fraction` | Cells | Share of 32,712 | Included land km² | What the flag is mostly |
|---:|---:|---:|---:|---|
| ≥ 0.10 | 3,447 | 10.54% | 83,134 | Snow 1,636; water 921; built 880; wetland 10 |
| ≥ 0.20 | 2,086 | 6.38% | 49,487 | Snow 1,332; water 413; built 335; wetland 6 |
| ≥ 0.50 | 955 | 2.92% | 21,994 | Snow 804; water 74; built 74; wetland 3 |

A 10% cut flags about one in ten screened cells, including many mixed urban-edge and valley cells that are not water- or ice-dominated. A 50% cut is almost a snow/ice mask (804 of 955). A 20% cut sits between those.

**Decision.** Do not drop cells from ranking at any of these cuts. The 0.00 class points already lower `landcover_score` in proportion to excluded cover. Silent deletion would hide cities, reservoirs, and glaciers from the output.

**Reporting.** Every scored row carries the three fractions above. Flag `high_excluded_landcover` when `excluded_class_fraction >= 0.20`. Also write `excluded_ge_10` and `excluded_ge_50` as diagnostic booleans so a later reader can apply a stricter or looser reading without rerunning the national features. Rank interpretation should quote how many High-category cells still have the 20% flag.

---

## 5. Road proximity

Mapped distance is not legal access, a drivable road, a bridge, or a right of way. OSM completeness varies by district.

### Group definitions (unchanged from Phase 8)

| Column | OSM `highway` values | Priority in this criterion | Baseline composite |
|---|---|---|---|
| `dist_major_m` | motorway, trunk, motorway_link, trunk_link | Highest | In |
| `dist_primary_m` | primary, primary_link | High | In |
| `dist_secondary_m` | secondary, secondary_link | Medium | In |
| `dist_tertiary_m` | tertiary, tertiary_link | Lower | In |
| `dist_local_m` | unclassified, residential, living_street, service, road | Out | Diagnostic |
| `dist_track_m` | track | Out | Diagnostic |
| `dist_nearest_vehicle_m` | minimum of the six | Out | Diagnostic |

Local roads and tracks stay out of the baseline composite. `dist_nearest_vehicle_m` is 0.88 correlated with local-road distance here, so using it would reward a cell that sits on a track.

### Why not `min()` of the four retained distances

In the 32,712-cell set the nearest of the four through-network groups is tertiary for 19,340 cells (59%). For 9,021 of those, the nearest major road is more than 25 km away. A single `min(major, primary, secondary, tertiary)` would let a nearby tertiary set the whole road score and ignore a more distant motorway or primary road.

### Formula (one road criterion)

Score each of the four groups with the same distance function, then combine with **fixed group weights**. The nearby lower-priority way cannot replace the higher-priority terms.

Distance function, `d` in metres:

```
f(d) =
    1.00                                      if d <= 2000
    1.00 + (d - 2000) / 8000 * (0.70 - 1.00)  if 2000 < d <= 10000
    0.70 + (d - 10000) / 15000 * (0.30 - 0.70) if 10000 < d <= 25000
    0.30 + (d - 25000) / 25000 * (0.00 - 0.30) if 25000 < d <= 50000
    0.00                                      if d > 50000
```

Bands: 0–2 km → 1.00; 2–10 km → 1.00 to 0.70; 10–25 km → 0.70 to 0.30; 25–50 km → 0.30 to 0.00; beyond 50 km → 0.00. The 50 km cap is a screening horizon so a 370 km primary-road outlier does not flatten the scale. It is not a claim that 49 km of desert is usable.

Group weights (sum to 1.00):

```
road_score = 0.40 * f(dist_major_m)
           + 0.30 * f(dist_primary_m)
           + 0.20 * f(dist_secondary_m)
           + 0.10 * f(dist_tertiary_m)
```

A cell sitting on a tertiary way and 40 km from every higher class scores at most 0.10 from that tertiary. A cell 1 km from a motorway scores 0.40 from the major term even if tertiary is far. That is the justification for not letting the nearest lower-priority road outweigh a more distant higher-priority road.

Local and track distances are written next to the score. They do not enter `road_score`.

---

## 6. Composite score and weights

```
MCDA_w = 100 × (w_solar × solar_score
              + w_terrain × terrain_score
              + w_land    × landcover_score
              + w_road    × road_score)
```

Each criterion score is in [0, 1]. Each scenario names all four weights. Each scenario sums to 1.00. Alternative vectors are sensitivity tests. They are not objectively optimal.

| Scenario | Role | w_solar | w_terrain | w_land | w_road | Sum | Purpose |
|---|---|---:|---:|---:|---:|---:|---|
| W0 | Baseline | 0.25 | 0.25 | 0.25 | 0.25 | 1.00 | Equal-weight starting rank, as in `PROJECT_CONTEXT.md`. |
| W1 | Sensitivity | 0.40 | 0.25 | 0.20 | 0.15 | 1.00 | Solar takes a larger share. Tests how much the rank is a 1° resource map. |
| W2 | Sensitivity | 0.20 | 0.35 | 0.30 | 0.15 | 1.00 | Terrain and land cover take larger shares. Tests slope and land-use emphasis. |
| W3 | Sensitivity | 0.25 | 0.20 | 0.20 | 0.35 | 1.00 | Road criterion takes a larger share. Tests OSM-distance influence. Still uses the four through-network groups, not tracks. |

No scenario is a “best” policy. W0 is the reported rank. W1–W3 exist to show movement.

### Categories (W0 tertiles)

Categories are defined only on cells that have a W0 composite, using that W0 score.

Let `q33` and `q67` be the 33rd and 67th percentiles of W0 in that set.

| Label | Rule |
|---|---|
| High | W0 > q67 |
| Medium | q33 ≤ W0 ≤ q67 |
| Low | W0 < q33 |

**Ties.** Many cells will share a W0 value because solar has only 84 unique parents. Equal scores are never split across High and Medium, or Medium and Low. A value exactly equal to `q33` or `q67` is Medium. High is strictly above `q67`. Low is strictly below `q33`. Medium may therefore contain more than one third of the cells.

These labels are **relative groups inside this screened national population**. They are not engineering feasibility classes, not “build / do not build,” and not comparable to another country’s tertiles.

### Sensitivity reporting (Phase 9B, not now)

1. Spearman rank correlation of each Wi against W0.
2. How many of the W0 top 1,000 cells leave the top 1,000 under W1, W2, and W3.
3. How many cells change High / Medium / Low relative to W0.
4. How many High cells carry `high_excluded_landcover`.

---

## 7. Criteria scoring table (implementation contract)

| Criterion | Source column(s) | Transform | Output |
|---|---|---|---|
| Solar | `solar_mean_complete_years` | `clip((x - 4.0) / 2.0, 0, 1)` | `solar_score` |
| Terrain | `slope_percent_below_10deg` | `x / 100` | `terrain_score` |
| Land cover | eleven `lc_*_proportion` | `Σ p_c s_c` | `landcover_score` |
| Roads | four through-network distances | `0.40 f(major)+0.30 f(primary)+0.20 f(secondary)+0.10 f(tertiary)` | `road_score` |
| Composite | four scores | `100 × weighted sum` for W0–W3 | `mcda_score_w0` … `mcda_score_w3` |

Always reported: `excluded_class_fraction`, `conditional_class_fraction`, `compatible_class_fraction`, `high_excluded_landcover`, `excluded_ge_10`, `excluded_ge_50`, `terrain_valid_coverage_percent`, slope diagnostics, local and track distances.

---

## 8. Source columns required for implementation

From `pakistan_candidate_features.csv` only. Do not write back to that file.

**Universe:** `eligible_for_screening`, `power_cell_in_inventory`

**Identity:** `candidate_id`, `grid_ix`, `grid_iy`, `center_longitude`, `center_latitude`, `analysis_longitude`, `analysis_latitude`, `included_area_km2`, `included_fraction`, `boundary_cell`, `power_cell_id`

**Solar:** `solar_mean_complete_years`, `solar_complete_month_count`, `solar_units`

**Terrain scored:** `slope_percent_below_10deg`  
**Terrain diagnostic:** `slope_mean_deg`, `slope_median_deg`, `slope_percent_below_5deg`, `slope_percent_below_15deg`, `terrain_valid_coverage_percent`, `slope_post_count`

**Land cover scored:** `lc_10_tree_proportion`, `lc_20_shrub_proportion`, `lc_30_grass_proportion`, `lc_40_crop_proportion`, `lc_50_built_proportion`, `lc_60_bare_proportion`, `lc_70_snow_proportion`, `lc_80_water_proportion`, `lc_90_wetland_proportion`, `lc_95_mangrove_proportion`, `lc_100_moss_proportion`  
**Land cover diagnostic:** `lc_nodata_fraction`

**Roads scored:** `dist_major_m`, `dist_primary_m`, `dist_secondary_m`, `dist_tertiary_m`  
**Roads diagnostic:** `dist_local_m`, `dist_track_m`, `dist_nearest_vehicle_m`, `road_search_complete`

Do not use `elev_mean_m` or `dist_nearest_vehicle_m` in the composite.

---

## 9. Assumptions and limits

1. **5 km is the candidate unit, not the solar resolution.** Neighbouring cells can share one POWER mean.
2. **Solar anchors 4.0 and 6.0** are this project’s screening assumptions, not engineering limits.
3. **Slope 10°** is a screening cutoff, not a construction specification.
4. **Land-cover points are a team judgment.** Bare land at 0.80 and cropland at 0.20 can be reversed by another team. W2 exists to show that movement.
5. **No protected-area, cadastral, or transmission layer** is in the table.
6. **OSM bias.** Better-mapped districts look closer to roads.
7. **Temporal mix.** SRTM, WorldCover 2021, OSM dated 20 November 2026, and POWER 1984–2025 are not the same year.
8. **The cell score is not weighted by `included_area_km2`.** Area belongs in later area summaries.
9. **Road distances are Albers metres**, not travel time, and not legal access.
10. **Class 100** is an ESA product label, not a field survey.
11. **Road group weights 0.40 / 0.30 / 0.20 / 0.10** are a project judgment that major and primary should count more than tertiary.

---

## 10. Proposed implementation outputs (Phase 9B, after approval)

Do not create these until this revision is approved:

- `data/processed/mcda/pakistan_mcda_scores.csv` — 32,712 screened rows
- `data/processed/mcda/pakistan_mcda_audit.csv` — rows withheld from ranking, plus flagged incomplete-terrain rows
- `docs/MCDA_RESULTS.md`

The national feature table stays read-only.

---

## 11. Decisions that still require approval

1. Solar formula `clip((x - 4.0) / 2.0, 0, 1)`, with 4.0 and 6.0 as relative screening anchors.
2. Terrain scored only as `slope_percent_below_10deg / 100`.
3. Land-cover class points, including bare/sparse at 0.80 not 1.00.
4. No hard drop from ranking on excluded land cover. Flag at ≥ 20%, and always report 10% / 20% / 50% fractions.
5. Road score `0.40 f(major) + 0.30 f(primary) + 0.20 f(secondary) + 0.10 f(tertiary)`, not `min()` of the four distances.
6. W0 equal 0.25; W1–W3 as named sensitivity vectors only.
7. High / Medium / Low from W0 tertiles, with boundary ties assigned to Medium.

Phase 9A revision stops here. No composites, ranks, or maps were computed.
