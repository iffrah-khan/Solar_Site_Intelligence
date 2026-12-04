# EDA report — NASA POWER monthly irradiance

**Data:** `data/processed/solar_monthly.csv` and `data/processed/power_cell_inventory.csv`. Neither file was modified.
**Script:** `src/solar_site/run_power_eda.py`, using `src/solar_site/power_analysis.py`.
**Figures and tables:** `outputs/eda/`.

The 42,924 rows are monthly observations of 84 native 1° cells. They are not 42,924 places.

## What was checked

| Check | Result |
| --- | --- |
| Monthly rows | 42,924 |
| Inventory rows | 84 |
| Unique cells in both files | 84 monthly, 84 inventory |
| Duplicate cell-month pairs | 0 |
| Duplicate inventory ids | 0 |
| Missing solar values | 0 |
| First and last month | 1984-01 to 2026-07 |
| Distinct year-months | 511 |
| Months form one contiguous run | True |
| Observations per cell | [511] |
| Complete calendar years | 1984–2025 (42 years) |
| Partial years | 2026 months 1,2,3,4,5,6,7 |
| Units | kW-hr/m^2/day |
| Parameter | ALLSKY_SFC_SW_DWN |

Parsed fields used in the analysis: `power_cell_id` (text), `latitude` and `longitude` (decimal degrees), `year` and `month` (integers), `allsky_sfc_sw_dwn` (float, kW-hr/m^2/day), `sources` (text). The inventory adds `api_geometry_elevation` (float, unit not stated by the POWER parameter block).

## How 2026 is handled

The table ends in July 2026. A mean of those seven months is not an annual mean. Historical comparisons below use the 42 complete years 1984–2025.

The January–July mean across cells is 5.7876 in complete years and 5.6595 in 2026. Those two numbers cover the same months. The complete-year mean of all twelve months is 5.4319. That twelve-month number is not compared with the 2026 seven-month mean.

Every cell has the same months, so including or excluding 2026 does not change which cells are present. It does change the level slightly. Ranking cells on the complete-year mean and ranking them on the mean of every available month, including January–July 2026, disagrees for 12 of 84 cells. The published ranking uses complete years.

## Descriptive statistics

Complete-year cell-months (42,336 values, 84 cells):

| Statistic | Value (kW-hr/m^2/day) |
| --- | ---: |
| Mean | 5.4319 |
| Median | 5.6249 |
| Sample standard deviation | 1.4049 |
| 25th percentile | 4.3128 |
| 75th percentile | 6.5822 |
| Minimum | 1.1436 |
| Maximum | 8.8666 |

The minimum and maximum are single cell-months. They are not properties of 42,924 locations.

## Figures

### 1. Geographic distribution — `outputs/eda/01_cell_mean_map.png`

Each square is the native 1° cell around an API centre that falls inside the geoBoundaries Pakistan outline. The colour is that cell's mean `ALLSKY_SFC_SW_DWN` for 1984–2025.

Cell means range from 4.2786 at PWR_35.5_75.5 (35.5°N, 75.5°E) to 6.1187 at PWR_30.5_66.5 (30.5°N, 66.5°E). The Pearson correlation of these cell means with latitude is -0.774 (higher cell means toward the south). The correlation with longitude is -0.860 (higher cell means toward the west). The map does not show irradiance inside a cell, and squares that cross the national outline still carry the cell value.

### 2. Monthly cycle — `outputs/eda/02_monthly_climatology.png`

The line is the mean of all complete-year cell-months in that calendar month. The band is the 25th to 75th percentile of those cell-months.

The highest monthly mean is May at 7.0794. The lowest is Dec at 3.4291. July is 6.3967, which is 0.6827 below May. This curve is the seasonal cycle. It is not a trend across years.

### 3. Seasons — `outputs/eda/03_seasonal_comparison.png`

Each point is one cell's mean over complete three-month seasons. Winter is December–February, spring is March–May, summer is June–August, and autumn is September–November.

| Season | Complete season-years | Mean of cell means | Lowest cell mean | Highest cell mean |
| --- | ---: | ---: | ---: | ---: |
| Winter | 42 | 3.8059 | 2.0634 | 4.6734 |
| Spring | 43 | 6.3463 | 4.4944 | 6.8995 |
| Summer | 42 | 6.5479 | 5.6806 | 7.8374 |
| Autumn | 42 | 5.0198 | 4.1068 | 5.6970 |

Among these four means, summer is highest (6.5479) and winter is lowest (3.8059). Spring minus summer is -0.2016 kW-hr/m^2/day. Winter 1984 is absent because December 1983 is not in the file. Spring has 43 season-years and summer has 42, because March–May 2026 are present and August 2026 is not. Autumn 2026 is absent for the same reason.

### 4. Latitude bands — `outputs/eda/04_latitude_band_comparison.png`

Cells are grouped by centre latitude. These bands are not administrative regions.

| Band | Cell-centre latitudes | Cells | Mean of cell means | Lowest cell | Highest cell |
| --- | --- | ---: | ---: | ---: | ---: |
| South | 24.5–27.5°N | 27 | 5.7391 | 5.5253 | 6.0513 |
| Central | 28.5–31.5°N | 35 | 5.5143 | 4.8827 | 6.1187 |
| North | 32.5–36.5°N | 22 | 4.9237 | 4.2786 | 5.3971 |

The south band has the highest mean of cell means (5.7391). The north band has the lowest (4.9237). The southern and northern ranges do not overlap: the highest northern cell mean is 5.3971 and the lowest southern cell mean is 5.5253. The central band runs from 4.8827 to 6.1187 and reaches both the southern and northern ranges. The Pearson correlation between cell latitude and the complete-year mean is -0.774 (n = 84 cells).

### 5. Distribution — `outputs/eda/05_irradiance_distribution.png`

The left panel is the 42,336 complete-year cell-months. Its sample standard deviation is 1.4049. The right panel is the 84 cell means. Their sample standard deviation is 0.4382. The monthly panel is wider because it includes the seasonal cycle. Reading the left-hand count as a count of sites would overstate the number of places by the number of repeated months.

### 6. Complete-year annual means — `outputs/eda/06_annual_means_complete_years.png`

Each point is the mean of all 84 cells and all 12 months in that year. 2026 is not plotted.

The mean of the annual values for 1984–2000 (SRB) is 5.4559. The mean for 2001–2025 (SYN1DEG) is 5.4155. The Pearson correlation between year and the national annual mean, across the 42 complete years, is -0.391. That correlation crosses the archive change at 2001, so it is not reported here as a climate trend.

## Ranked cells

Ranking statistic: mean `ALLSKY_SFC_SW_DWN` over 1984–2025. Rank 1 is the highest mean. The full list is `outputs/eda/location_ranks.csv`.

Highest five:

- PWR_30.5_66.5 at 30.5°N, 66.5°E, mean 6.1187
- PWR_27.5_64.5 at 27.5°N, 64.5°E, mean 6.0513
- PWR_27.5_65.5 at 27.5°N, 65.5°E, mean 6.0327
- PWR_27.5_63.5 at 27.5°N, 63.5°E, mean 6.0298
- PWR_29.5_66.5 at 29.5°N, 66.5°E, mean 6.0128

Lowest five:

- PWR_35.5_75.5 at 35.5°N, 75.5°E, mean 4.2786
- PWR_36.5_73.5 at 36.5°N, 73.5°E, mean 4.4520
- PWR_35.5_72.5 at 35.5°N, 72.5°E, mean 4.4822
- PWR_35.5_74.5 at 35.5°N, 74.5°E, mean 4.5189
- PWR_35.5_73.5 at 35.5°N, 73.5°E, mean 4.5963

## Other numerical associations

Computed on the 84 cell means, not on the monthly rows:

| Pair | n | Pearson r |
| --- | ---: | ---: |
| Latitude and complete-year mean | 84 | -0.774 |
| Longitude and complete-year mean | 84 | -0.860 |
| API geometry elevation and complete-year mean | 84 | -0.420 |
| Year and national annual mean | 42 | -0.391 |

The absolute correlation with longitude (0.860) is larger than the absolute correlation with latitude (0.774). These two coordinates are not separate experiments: the northeastern cells are both farther north and farther east, and several of them also have high API elevation coordinates. The elevation coordinate from the POWER geometry has r = -0.420 with the cell mean. That coordinate was not given a unit in the parameter metadata, and it is not an SRTM elevation.

## Limitations

- The spatial support is about 1°. Neighbouring analysis locations inside one square would share this value. None were created.
- 2026 stops in July. Seasonal and annual comparisons use complete seasons and complete years.
- SRB (through 2000) and SYN1DEG (from 2001) are different source labels in the file. A step or a correlation across 2001 is not, by itself, a change in climate.
- Latitude bands are a grouping of the cell centres. Province boundaries were not used.
- The national outline is geoBoundaries `PAK-ADM0-80972501`. A 1° square is kept when its centre is inside that outline, including where the square extends outside it.
- No slope, land cover, or road distance is in these figures. SRTM, WorldCover, and OSM were not part of this analysis.
- Pearson's r describes a straight-line association. It does not identify a cause.

## Reuse

`power_analysis.py` loads and validates the tables, builds cell means, builds monthly and seasonal summaries, and ranks cells. The default rank statistic is `mean_complete_years`. Callers that want January–July 2026 must ask for `mean_partial_2026_jan_jul` by name. The plotting script is separate so a web app can import the summaries without matplotlib.
