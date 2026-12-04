"""Write NASA POWER exploratory figures and tables.

Reads the processed monthly file and the cell inventory. Does not modify them.

    .venv\\Scripts\\python.exe src\\solar_site\\run_power_eda.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import Rectangle

from solar_site.collect_nasa_power_monthly import load_polygons
from solar_site.power_analysis import (
    PARTIAL_MONTHS,
    PARTIAL_YEAR,
    SEASON_ORDER,
    annual_means,
    band_summary,
    cell_season_means,
    correlations,
    describe,
    load_inventory,
    load_monthly,
    location_statistics,
    monthly_climatology,
    period_mean,
    rank_locations,
    seasonal_summary,
    source_period_means,
    validate_tables,
)

ROOT = Path(__file__).resolve().parents[2]
MONTHLY_PATH = ROOT / "data" / "processed" / "solar_monthly.csv"
INVENTORY_PATH = ROOT / "data" / "processed" / "power_cell_inventory.csv"
BOUNDARY_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0.geojson"
OUT_DIR = ROOT / "outputs" / "eda"
REPORT_PATH = ROOT / "docs" / "EDA_REPORT.md"
UNIT = "kW-hr/m$^2$/day"
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _plain(value) for key, value in row.items()})


def _plain(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, list):
        return "|".join(str(item) for item in value)
    return value


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "not defined"
    return f"{value:.{digits}f}"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _draw_boundary(axis, polygons) -> None:
    patches = []
    for rings in polygons:
        if not rings:
            continue
        patches.append(MplPolygon(rings[0], closed=True))
    collection = PatchCollection(
        patches,
        facecolor="#f4f1ea",
        edgecolor="#4a4a4a",
        linewidth=0.6,
        zorder=1,
    )
    axis.add_collection(collection)


def plot_map(locations: list[dict], polygons, path: Path) -> None:
    figure = plt.figure(figsize=(8.8, 9.0))
    axis = figure.add_axes([0.12, 0.16, 0.70, 0.74])
    color_axis = figure.add_axes([0.86, 0.16, 0.03, 0.74])
    _draw_boundary(axis, polygons)
    patches = []
    values = []
    for row in locations:
        patches.append(Rectangle((row["longitude"] - 0.5, row["latitude"] - 0.5), 1.0, 1.0))
        values.append(row["mean_complete_years"])
    cells = PatchCollection(patches, cmap="YlOrRd", edgecolor="#333333", linewidth=0.35, zorder=2)
    cells.set_array(values)
    axis.add_collection(cells)
    bar = figure.colorbar(cells, cax=color_axis)
    bar.set_label("1984–2025 mean\n" + UNIT)
    axis.set_title("Mean all-sky shortwave irradiance by NASA POWER cell\nPakistan, January 1984–December 2025")
    axis.set_xlabel("Longitude (degrees east, WGS84)")
    axis.set_ylabel("Latitude (degrees north, WGS84)")
    axis.set_xlim(60.2, 78.0)
    axis.set_ylim(23.2, 37.6)
    axis.set_aspect("equal", adjustable="box")
    figure.text(
        0.12,
        0.02,
        "Each square is one native 1° POWER cell, centred on the API coordinate.\n"
        "Squares that cross the border still use that cell's value. 2026 is excluded because the series ends in July. No values were interpolated.",
        fontsize=8,
        va="bottom",
    )
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_monthly(climatology: list[dict], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.2, 5.4))
    means = [row["mean"] for row in climatology]
    axis.plot(range(1, 13), means, color="#b45309", marker="o", linewidth=2)
    axis.fill_between(
        range(1, 13),
        [row["p25"] for row in climatology],
        [row["p75"] for row in climatology],
        color="#fdba74",
        alpha=0.45,
        label="25th–75th percentile of cell-months",
    )
    axis.plot(range(1, 13), means, color="#b45309", marker="o", linewidth=2, label="Mean of cell-months")
    axis.set_xticks(range(1, 13), MONTH_NAMES)
    axis.set_ylabel(f"ALLSKY_SFC_SW_DWN ({UNIT})")
    axis.set_xlabel("Calendar month")
    axis.set_title("Monthly irradiance cycle, 84 POWER cells\nComplete years 1984–2025 only")
    axis.legend(frameon=False, fontsize=9)
    axis.set_ylim(0, max(means) + 1.5)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.text(
        0.01,
        0.01,
        "2026 is omitted. The band is the spread of monthly cell values, not a confidence interval.",
        fontsize=8,
    )
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_seasons(seasons: list[dict], cell_rows: list[dict], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.4, 5.4))
    positions = list(range(len(SEASON_ORDER)))
    series = []
    labels = []
    for index, name in enumerate(SEASON_ORDER):
        values = [row["mean_allsky_sfc_sw_dwn"] for row in cell_rows if row["season"] == name]
        series.append(values)
        labels.append(name.capitalize())
    box = axis.boxplot(series, positions=positions, widths=0.55, patch_artist=True, showfliers=False)
    for patch in box["boxes"]:
        patch.set_facecolor("#fed7aa")
        patch.set_edgecolor("#9a3412")
    for index, values in enumerate(series):
        axis.scatter(
            [index] * len(values),
            values,
            s=18,
            color="#7c2d12",
            alpha=0.75,
            zorder=3,
        )
    axis.set_xticks(positions, labels)
    axis.set_ylabel(f"Cell mean of ALLSKY_SFC_SW_DWN ({UNIT})")
    axis.set_title("Seasonal irradiance by POWER cell\nComplete three-month seasons only")
    axis.set_ylim(min(min(values) for values in series) - 0.4, max(max(values) for values in series) + 0.4)
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    figure.text(
        0.01,
        0.01,
        "Each point is one of 84 cells. Winter is Dec–Feb, labeled by the January year (1984 excluded).\n"
        "Summer and autumn 2026 are excluded. Year counts are in the EDA report.",
        fontsize=8,
    )
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_bands(locations: list[dict], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 5.4))
    order = ("south", "central", "north")
    labels = {
        "south": "South\n24.5–27.5°N",
        "central": "Central\n28.5–31.5°N",
        "north": "North\n32.5–36.5°N",
    }
    series = []
    tick_labels = []
    for index, name in enumerate(order):
        values = [row["mean_complete_years"] for row in locations if row["latitude_band"] == name]
        series.append(values)
        tick_labels.append(f"{labels[name]}\n{len(values)} cells")
        axis.scatter([index] * len(values), values, s=28, color="#1d4ed8", zorder=3)
    axis.boxplot(series, positions=list(range(3)), widths=0.45, showfliers=False)
    axis.set_xticks(range(3), tick_labels)
    axis.set_ylabel(f"Cell mean, 1984–2025 ({UNIT})")
    axis.set_title("Complete-year mean irradiance by latitude band\nOne point is one 1° POWER cell")
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.text(
        0.01,
        0.01,
        "Bands are groups of cell-centre latitudes, not provinces. 2026 is not included in these means.",
        fontsize=8,
    )
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_distribution(monthly: list[dict], locations: list[dict], full_years: set[int], path: Path) -> None:
    monthly_values = [row["allsky_sfc_sw_dwn"] for row in monthly if row["year"] in full_years]
    cell_values = [row["mean_complete_years"] for row in locations]
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 5.0))
    axes[0].hist(monthly_values, bins=24, color="#c2410c", edgecolor="white")
    axes[0].set_title("Monthly observations, 1984–2025")
    axes[0].set_xlabel(f"ALLSKY_SFC_SW_DWN ({UNIT})")
    axes[0].set_ylabel("Number of cell-months")
    axes[1].hist(cell_values, bins=12, color="#1d4ed8", edgecolor="white")
    axes[1].set_title("One mean per POWER cell, 1984–2025")
    axes[1].set_xlabel(f"Cell mean ({UNIT})")
    axes[1].set_ylabel("Number of cells")
    figure.suptitle("Distribution of irradiance: repeated months are not extra locations")
    figure.tight_layout(rect=(0, 0.08, 1, 0.94))
    figure.text(
        0.01,
        0.01,
        f"Left: {len(monthly_values):,} cell-months from {len(cell_values)} cells. "
        "Right: one complete-year mean per cell. 2026 is excluded.",
        fontsize=8,
    )
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_annual(annual: list[dict], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.2, 5.2))
    years = [row["year"] for row in annual]
    means = [row["mean"] for row in annual]
    axis.plot(years, means, color="#0f766e", marker="o", markersize=3.5, linewidth=1.4)
    axis.axvline(2000.5, color="#6b7280", linestyle="--", linewidth=1)
    axis.text(2000.7, min(means) + 0.02, "SYN1DEG starts\n(2001)", fontsize=8, color="#374151")
    axis.set_xlabel("Year")
    axis.set_ylabel(f"Mean of all cell-months ({UNIT})")
    axis.set_title("Annual mean irradiance across 84 POWER cells\nComplete years only; 2026 is not shown")
    axis.set_xlim(1983.5, 2025.5)
    figure.tight_layout(rect=(0, 0.10, 1, 1))
    figure.text(
        0.01,
        0.01,
        "Each point averages 84 cells and 12 months. 1984–2000 are SRB. 2001–2025 are SYN1DEG. "
        "A change at 2001 can be an archive difference.",
        fontsize=8,
    )
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _rank_moves(left: list[dict], right: list[dict]) -> int:
    right_rank = {row["power_cell_id"]: row["rank"] for row in right}
    return sum(1 for row in left if right_rank.get(row["power_cell_id"]) != row["rank"])


def write_report(payload: dict) -> None:
    checks = payload["validation"]
    overall = payload["describe_complete_years"]
    partial = payload["describe_2026_jan_jul"]
    same_months = payload["describe_jan_jul_complete_years"]
    bands = {row["latitude_band"]: row for row in payload["bands"]}
    seasons = {row["season"]: row for row in payload["seasons"]}
    months = payload["monthly_climatology"]
    peak = max(months, key=lambda row: row["mean"])
    low = min(months, key=lambda row: row["mean"])
    season_peak = max(payload["seasons"], key=lambda row: row["cell_mean_mean"])
    season_low = min(payload["seasons"], key=lambda row: row["cell_mean_mean"])
    band_peak = max(payload["bands"], key=lambda row: row["mean"])
    band_low = min(payload["bands"], key=lambda row: row["mean"])
    corr = {row["x"]: row for row in payload["correlations"]}
    periods = {row["sources"]: row for row in payload["source_periods"]}
    top = payload["ranks"][:5]
    bottom = list(reversed(payload["ranks"][-5:]))
    full_year_list = checks["complete_years"]
    lat_r = corr["latitude"]["pearson_r"]
    lon_r = corr["longitude"]["pearson_r"]
    lat_direction = "higher cell means toward the south" if lat_r < 0 else "higher cell means toward the north"
    lon_direction = "higher cell means toward the west" if lon_r < 0 else "higher cell means toward the east"
    central_reaches_both = (
        bands["central"]["minimum"] < bands["north"]["maximum"]
        and bands["central"]["maximum"] > bands["south"]["minimum"]
    )
    central_clause = (
        f"The central band runs from {_fmt(bands['central']['minimum'])} to {_fmt(bands['central']['maximum'])}"
        + (
            " and reaches both the southern and northern ranges."
            if central_reaches_both
            else "."
        )
    )

    def cell_line(row: dict) -> str:
        return (
            f"{row['power_cell_id']} at {row['latitude']}°N, {row['longitude']}°E, "
            f"mean {_fmt(row['mean_complete_years'])}"
        )

    text = f"""# EDA report — NASA POWER monthly irradiance

**Data:** `data/processed/solar_monthly.csv` and `data/processed/power_cell_inventory.csv`. Neither file was modified.
**Script:** `src/solar_site/run_power_eda.py`, using `src/solar_site/power_analysis.py`.
**Figures and tables:** `outputs/eda/`.

The {checks["monthly_row_count"]:,} rows are monthly observations of {checks["unique_cells_in_monthly"]} native 1° cells. They are not {checks["monthly_row_count"]:,} places.

## What was checked

| Check | Result |
| --- | --- |
| Monthly rows | {checks["monthly_row_count"]:,} |
| Inventory rows | {checks["inventory_row_count"]} |
| Unique cells in both files | {checks["unique_cells_in_monthly"]} monthly, {checks["unique_cells_in_inventory"]} inventory |
| Duplicate cell-month pairs | {checks["duplicate_cell_month_pairs"]} |
| Duplicate inventory ids | {checks["duplicate_inventory_ids"]} |
| Missing solar values | {checks["missing_solar_values"]} |
| First and last month | {checks["first_month"]} to {checks["last_month"]} |
| Distinct year-months | {checks["distinct_year_months"]} |
| Months form one contiguous run | {checks["months_are_contiguous"]} |
| Observations per cell | {checks["observations_per_cell"]} |
| Complete calendar years | {full_year_list[0]}–{full_year_list[-1]} ({len(full_year_list)} years) |
| Partial years | {", ".join(str(item["year"]) + " months " + ",".join(str(month) for month in item["months"]) for item in checks["partial_years"])} |
| Units | {", ".join(checks["units"])} |
| Parameter | {", ".join(checks["parameters"])} |

Parsed fields used in the analysis: `power_cell_id` (text), `latitude` and `longitude` (decimal degrees), `year` and `month` (integers), `allsky_sfc_sw_dwn` (float, {checks["units"][0]}), `sources` (text). The inventory adds `api_geometry_elevation` (float, unit not stated by the POWER parameter block).

## How 2026 is handled

The table ends in July 2026. A mean of those seven months is not an annual mean. Historical comparisons below use the {len(full_year_list)} complete years {full_year_list[0]}–{full_year_list[-1]}.

The January–July mean across cells is {_fmt(same_months["mean"])} in complete years and {_fmt(partial["mean"])} in 2026. Those two numbers cover the same months. The complete-year mean of all twelve months is {_fmt(overall["mean"])}. That twelve-month number is not compared with the 2026 seven-month mean.

Every cell has the same months, so including or excluding 2026 does not change which cells are present. It does change the level slightly. Ranking cells on the complete-year mean and ranking them on the mean of every available month, including January–July 2026, disagrees for {payload["rank_changes_if_2026_included"]} of {checks["unique_cells_in_monthly"]} cells. The published ranking uses complete years.

## Descriptive statistics

Complete-year cell-months ({overall["count"]:,} values, {checks["unique_cells_in_monthly"]} cells):

| Statistic | Value ({checks["units"][0]}) |
| --- | ---: |
| Mean | {_fmt(overall["mean"])} |
| Median | {_fmt(overall["median"])} |
| Sample standard deviation | {_fmt(overall["stdev_sample"])} |
| 25th percentile | {_fmt(overall["p25"])} |
| 75th percentile | {_fmt(overall["p75"])} |
| Minimum | {_fmt(overall["minimum"])} |
| Maximum | {_fmt(overall["maximum"])} |

The minimum and maximum are single cell-months. They are not properties of 42,924 locations.

## Figures

### 1. Geographic distribution — `outputs/eda/01_cell_mean_map.png`

Each square is the native 1° cell around an API centre that falls inside the geoBoundaries Pakistan outline. The colour is that cell's mean `ALLSKY_SFC_SW_DWN` for 1984–2025.

Cell means range from {_fmt(payload["cell_mean_min"])} at {payload["lowest_cell"]["power_cell_id"]} ({payload["lowest_cell"]["latitude"]}°N, {payload["lowest_cell"]["longitude"]}°E) to {_fmt(payload["cell_mean_max"])} at {payload["highest_cell"]["power_cell_id"]} ({payload["highest_cell"]["latitude"]}°N, {payload["highest_cell"]["longitude"]}°E). The Pearson correlation of these cell means with latitude is {_fmt(lat_r, 3)} ({lat_direction}). The correlation with longitude is {_fmt(lon_r, 3)} ({lon_direction}). The map does not show irradiance inside a cell, and squares that cross the national outline still carry the cell value.

### 2. Monthly cycle — `outputs/eda/02_monthly_climatology.png`

The line is the mean of all complete-year cell-months in that calendar month. The band is the 25th to 75th percentile of those cell-months.

The highest monthly mean is {MONTH_NAMES[peak["month"] - 1]} at {_fmt(peak["mean"])}. The lowest is {MONTH_NAMES[low["month"] - 1]} at {_fmt(low["mean"])}. July is {_fmt(months[6]["mean"])}, which is {_fmt(months[4]["mean"] - months[6]["mean"])} below May. This curve is the seasonal cycle. It is not a trend across years.

### 3. Seasons — `outputs/eda/03_seasonal_comparison.png`

Each point is one cell's mean over complete three-month seasons. Winter is December–February, spring is March–May, summer is June–August, and autumn is September–November.

| Season | Complete season-years | Mean of cell means | Lowest cell mean | Highest cell mean |
| --- | ---: | ---: | ---: | ---: |
| Winter | {seasons["winter"]["season_year_count"]} | {_fmt(seasons["winter"]["cell_mean_mean"])} | {_fmt(seasons["winter"]["cell_mean_minimum"])} | {_fmt(seasons["winter"]["cell_mean_maximum"])} |
| Spring | {seasons["spring"]["season_year_count"]} | {_fmt(seasons["spring"]["cell_mean_mean"])} | {_fmt(seasons["spring"]["cell_mean_minimum"])} | {_fmt(seasons["spring"]["cell_mean_maximum"])} |
| Summer | {seasons["summer"]["season_year_count"]} | {_fmt(seasons["summer"]["cell_mean_mean"])} | {_fmt(seasons["summer"]["cell_mean_minimum"])} | {_fmt(seasons["summer"]["cell_mean_maximum"])} |
| Autumn | {seasons["autumn"]["season_year_count"]} | {_fmt(seasons["autumn"]["cell_mean_mean"])} | {_fmt(seasons["autumn"]["cell_mean_minimum"])} | {_fmt(seasons["autumn"]["cell_mean_maximum"])} |

Among these four means, {season_peak["season"]} is highest ({_fmt(season_peak["cell_mean_mean"])}) and {season_low["season"]} is lowest ({_fmt(season_low["cell_mean_mean"])}). Spring minus summer is {_fmt(seasons["spring"]["cell_mean_mean"] - seasons["summer"]["cell_mean_mean"])} {checks["units"][0]}. Winter 1984 is absent because December 1983 is not in the file. Spring has {seasons["spring"]["season_year_count"]} season-years and summer has {seasons["summer"]["season_year_count"]}, because March–May 2026 are present and August 2026 is not. Autumn 2026 is absent for the same reason.

### 4. Latitude bands — `outputs/eda/04_latitude_band_comparison.png`

Cells are grouped by centre latitude. These bands are not administrative regions.

| Band | Cell-centre latitudes | Cells | Mean of cell means | Lowest cell | Highest cell |
| --- | --- | ---: | ---: | ---: | ---: |
| South | 24.5–27.5°N | {bands["south"]["cell_count"]} | {_fmt(bands["south"]["mean"])} | {_fmt(bands["south"]["minimum"])} | {_fmt(bands["south"]["maximum"])} |
| Central | 28.5–31.5°N | {bands["central"]["cell_count"]} | {_fmt(bands["central"]["mean"])} | {_fmt(bands["central"]["minimum"])} | {_fmt(bands["central"]["maximum"])} |
| North | 32.5–36.5°N | {bands["north"]["cell_count"]} | {_fmt(bands["north"]["mean"])} | {_fmt(bands["north"]["minimum"])} | {_fmt(bands["north"]["maximum"])} |

The {band_peak["latitude_band"]} band has the highest mean of cell means ({_fmt(band_peak["mean"])}). The {band_low["latitude_band"]} band has the lowest ({_fmt(band_low["mean"])}). The southern and northern ranges {("overlap" if bands["north"]["maximum"] > bands["south"]["minimum"] else "do not overlap")}: the highest northern cell mean is {_fmt(bands["north"]["maximum"])} and the lowest southern cell mean is {_fmt(bands["south"]["minimum"])}. {central_clause} The Pearson correlation between cell latitude and the complete-year mean is {_fmt(corr["latitude"]["pearson_r"], 3)} (n = {corr["latitude"]["n"]} cells).

### 5. Distribution — `outputs/eda/05_irradiance_distribution.png`

The left panel is the {overall["count"]:,} complete-year cell-months. Its sample standard deviation is {_fmt(overall["stdev_sample"])}. The right panel is the {checks["unique_cells_in_monthly"]} cell means. Their sample standard deviation is {_fmt(payload["cell_mean_stdev"])}. The monthly panel is wider because it includes the seasonal cycle. Reading the left-hand count as a count of sites would overstate the number of places by the number of repeated months.

### 6. Complete-year annual means — `outputs/eda/06_annual_means_complete_years.png`

Each point is the mean of all 84 cells and all 12 months in that year. 2026 is not plotted.

The mean of the annual values for 1984–2000 (SRB) is {_fmt(periods["SRB"]["mean"])}. The mean for 2001–2025 (SYN1DEG) is {_fmt(periods["SYN1DEG"]["mean"])}. The Pearson correlation between year and the national annual mean, across the {len(payload["annual"])} complete years, is {_fmt(corr["year"]["pearson_r"], 3)}. That correlation crosses the archive change at 2001, so it is not reported here as a climate trend.

## Ranked cells

Ranking statistic: mean `ALLSKY_SFC_SW_DWN` over 1984–2025. Rank 1 is the highest mean. The full list is `outputs/eda/location_ranks.csv`.

Highest five:

{chr(10).join(f"- {cell_line(row)}" for row in top)}

Lowest five:

{chr(10).join(f"- {cell_line(row)}" for row in bottom)}

## Other numerical associations

Computed on the {corr["latitude"]["n"]} cell means, not on the monthly rows:

| Pair | n | Pearson r |
| --- | ---: | ---: |
| Latitude and complete-year mean | {corr["latitude"]["n"]} | {_fmt(corr["latitude"]["pearson_r"], 3)} |
| Longitude and complete-year mean | {corr["longitude"]["n"]} | {_fmt(corr["longitude"]["pearson_r"], 3)} |
| API geometry elevation and complete-year mean | {corr["api_geometry_elevation"]["n"]} | {_fmt(corr["api_geometry_elevation"]["pearson_r"], 3)} |
| Year and national annual mean | {corr["year"]["n"]} | {_fmt(corr["year"]["pearson_r"], 3)} |

The absolute correlation with longitude ({_fmt(abs(lon_r), 3)}) is {"larger than" if abs(lon_r) > abs(lat_r) else "smaller than"} the absolute correlation with latitude ({_fmt(abs(lat_r), 3)}). These two coordinates are not separate experiments: the northeastern cells are both farther north and farther east, and several of them also have high API elevation coordinates. The elevation coordinate from the POWER geometry has r = {_fmt(corr["api_geometry_elevation"]["pearson_r"], 3)} with the cell mean. That coordinate was not given a unit in the parameter metadata, and it is not an SRTM elevation.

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
"""
    REPORT_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    _style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly = load_monthly(MONTHLY_PATH)
    inventory = load_inventory(INVENTORY_PATH)
    checks = validate_tables(monthly, inventory)
    if not checks["balanced_panel"] or not checks["ids_match"]:
        raise RuntimeError(f"Validation failed: {json.dumps(checks)}")
    locations = location_statistics(monthly, inventory)
    ranks = rank_locations(monthly, inventory, "mean_complete_years")
    ranks_with_2026 = rank_locations(monthly, inventory, "mean_all_available_months")
    climatology = monthly_climatology(monthly)
    seasons = seasonal_summary(monthly)
    cell_seasons = cell_season_means(monthly)
    annual = annual_means(monthly)
    bands = band_summary(locations)
    corr = correlations(locations, annual)
    periods = source_period_means(annual)
    full_years = set(checks["complete_years"])
    complete_values = [row["allsky_sfc_sw_dwn"] for row in monthly if row["year"] in full_years]
    cell_means = [row["mean_complete_years"] for row in locations]

    polygons, _properties = load_polygons(BOUNDARY_PATH)
    plot_map(locations, polygons, OUT_DIR / "01_cell_mean_map.png")
    plot_monthly(climatology, OUT_DIR / "02_monthly_climatology.png")
    plot_seasons(seasons, cell_seasons, OUT_DIR / "03_seasonal_comparison.png")
    plot_bands(locations, OUT_DIR / "04_latitude_band_comparison.png")
    plot_distribution(monthly, locations, full_years, OUT_DIR / "05_irradiance_distribution.png")
    plot_annual(annual, OUT_DIR / "06_annual_means_complete_years.png")

    rank_rows = []
    for row in ranks:
        rank_rows.append(
            {
                "rank": row["rank"],
                "power_cell_id": row["power_cell_id"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "latitude_band": row["latitude_band"],
                "mean_complete_years": row["mean_complete_years"],
                "complete_year_observation_count": row["complete_year_observation_count"],
                "mean_partial_2026_jan_jul": row["mean_partial_2026_jan_jul"],
                "partial_2026_observation_count": row["partial_2026_observation_count"],
                "mean_all_available_months": row["mean_all_available_months"],
                "minimum_complete_years": row["minimum_complete_years"],
                "maximum_complete_years": row["maximum_complete_years"],
                "api_geometry_elevation": row["api_geometry_elevation"],
                "rank_statistic": row["rank_statistic"],
            }
        )
    _write_csv(OUT_DIR / "location_ranks.csv", rank_rows)
    _write_csv(
        OUT_DIR / "monthly_climatology.csv",
        [
            {
                "month": row["month"],
                "mean": row["mean"],
                "median": row["median"],
                "stdev_sample": row["stdev_sample"],
                "p25": row["p25"],
                "p75": row["p75"],
                "minimum": row["minimum"],
                "maximum": row["maximum"],
                "count": row["count"],
                "cell_count": row["cell_count"],
                "year_count": row["year_count"],
                "includes_partial_2026": row["includes_partial_2026"],
            }
            for row in climatology
        ],
    )
    _write_csv(
        OUT_DIR / "seasonal_summary.csv",
        [
            {
                "season": row["season"],
                "season_year_count": row["season_year_count"],
                "season_years": row["season_years"],
                "cell_mean_mean": row["cell_mean_mean"],
                "cell_mean_stdev": row["cell_mean_stdev"],
                "cell_mean_minimum": row["cell_mean_minimum"],
                "cell_mean_maximum": row["cell_mean_maximum"],
                "cell_count": row["cell_count"],
                "observation_count": row["count"],
                "partial_2026_included": row["partial_2026_included"],
            }
            for row in seasons
        ],
    )
    _write_csv(
        OUT_DIR / "annual_means_complete_years.csv",
        annual,
    )

    payload = {
        "validation": checks,
        "describe_complete_years": describe(complete_values),
        "describe_2026_jan_jul": period_mean(
            monthly, years={PARTIAL_YEAR}, months=PARTIAL_MONTHS
        ),
        "describe_jan_jul_complete_years": period_mean(
            monthly, years=full_years, months=PARTIAL_MONTHS
        ),
        "bands": bands,
        "seasons": seasons,
        "monthly_climatology": climatology,
        "correlations": corr,
        "source_periods": periods,
        "annual": annual,
        "ranks": ranks,
        "highest_cell": ranks[0],
        "lowest_cell": ranks[-1],
        "cell_mean_min": min(cell_means),
        "cell_mean_max": max(cell_means),
        "cell_mean_stdev": describe(cell_means)["stdev_sample"],
        "rank_changes_if_2026_included": _rank_moves(ranks, ranks_with_2026),
    }
    summary_path = OUT_DIR / "eda_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "unique_cells": checks["unique_cells_in_monthly"],
                "monthly_rows": checks["monthly_row_count"],
                "complete_years": checks["complete_years"],
                "partial_years": checks["partial_years"],
                "complete_year_mean": payload["describe_complete_years"]["mean"],
                "jan_jul_complete_year_mean": payload["describe_jan_jul_complete_years"]["mean"],
                "jan_jul_2026_mean": payload["describe_2026_jan_jul"]["mean"],
                "highest_cell": ranks[0]["power_cell_id"],
                "highest_mean": ranks[0]["mean_complete_years"],
                "lowest_cell": ranks[-1]["power_cell_id"],
                "lowest_mean": ranks[-1]["mean_complete_years"],
                "bands": [
                    {"band": row["latitude_band"], "cells": row["cell_count"], "mean": row["mean"]}
                    for row in bands
                ],
                "seasons": [
                    {"season": row["season"], "years": row["season_year_count"], "mean": row["cell_mean_mean"]}
                    for row in seasons
                ],
                "correlations": [
                    {"x": row["x"], "r": row["pearson_r"], "n": row["n"]} for row in corr
                ],
                "source_period_means": [
                    {"sources": row["sources"], "mean": row["mean"]} for row in periods
                ],
                "rank_changes_if_2026_included": payload["rank_changes_if_2026_included"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_report(payload)
    print(summary_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
