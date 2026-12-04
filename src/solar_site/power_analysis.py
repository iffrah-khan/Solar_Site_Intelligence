"""Reusable summaries of the NASA POWER monthly series.

The functions read the processed tables and return plain dictionaries.
They do not modify those tables, interpolate values, or treat a month
as an extra geographic location.

A future web app can import this module without matplotlib.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

PARAMETER = "ALLSKY_SFC_SW_DWN"
UNITS = "kW-hr/m^2/day"
PARTIAL_YEAR = 2026
PARTIAL_MONTHS = (1, 2, 3, 4, 5, 6, 7)

# Meteorological seasons for the Northern Hemisphere.
# Winter is labeled by the year of January, so it includes December of the previous year.
SEASON_MONTHS = {
    "winter": (12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
}
SEASON_ORDER = ("winter", "spring", "summer", "autumn")

# Bands are cuts on the 1° cell-centre latitude. They are not provinces.
LATITUDE_BANDS = (
    ("south", 24.5, 27.5),
    ("central", 28.5, 31.5),
    ("north", 32.5, 36.5),
)


def latitude_band(latitude: float) -> str:
    if latitude <= 27.5:
        return "south"
    if latitude <= 31.5:
        return "central"
    return "north"


def _as_float(value: str) -> float:
    return float(value)


def _as_int(value: str) -> int:
    return int(value)


def load_monthly(path: Path) -> list[dict]:
    """Load solar_monthly.csv. Raises if the solar column or the id is empty."""
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "allsky_sfc_sw_dwn" not in reader.fieldnames:
            raise ValueError(f"{path} does not have the expected monthly columns.")
        for line_number, raw in enumerate(reader, start=2):
            solar = raw.get("allsky_sfc_sw_dwn", "")
            cell = raw.get("power_cell_id", "")
            if solar == "" or cell == "":
                raise ValueError(f"{path} line {line_number} is missing a cell id or a solar value.")
            rows.append(
                {
                    "power_cell_id": cell,
                    "latitude": _as_float(raw["latitude"]),
                    "longitude": _as_float(raw["longitude"]),
                    "date": raw["date"],
                    "year": _as_int(raw["year"]),
                    "month": _as_int(raw["month"]),
                    "allsky_sfc_sw_dwn": _as_float(solar),
                    "units": raw.get("units", ""),
                    "parameter": raw.get("parameter", ""),
                    "sources": raw.get("sources", ""),
                }
            )
    return rows


def load_inventory(path: Path) -> list[dict]:
    """Load the one-row-per-cell inventory."""
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "power_cell_id" not in reader.fieldnames:
            raise ValueError(f"{path} does not have the expected inventory columns.")
        for raw in reader:
            elevation = raw.get("api_geometry_elevation", "")
            rows.append(
                {
                    "power_cell_id": raw["power_cell_id"],
                    "latitude": _as_float(raw["latitude"]),
                    "longitude": _as_float(raw["longitude"]),
                    "api_geometry_elevation": _as_float(elevation) if elevation != "" else None,
                    "native_grid_spacing_deg": raw.get("native_grid_spacing_deg", ""),
                    "observation_count": _as_int(raw["observation_count"]) if raw.get("observation_count") else None,
                    "missing_count": _as_int(raw["missing_count"]) if raw.get("missing_count") else None,
                    "start_date": raw.get("start_date", ""),
                    "end_date": raw.get("end_date", ""),
                    "parameter": raw.get("parameter", ""),
                    "units": raw.get("units", ""),
                    "boundary_id": raw.get("boundary_id", ""),
                }
            )
    return rows


def describe(values: list[float]) -> dict:
    """Sample descriptive statistics. stdev is the sample standard deviation."""
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    count = len(ordered)

    def quantile(probability: float) -> float:
        if count == 1:
            return ordered[0]
        position = (count - 1) * probability
        low = math.floor(position)
        high = math.ceil(position)
        if low == high:
            return ordered[low]
        weight = position - low
        return ordered[low] * (1 - weight) + ordered[high] * weight

    return {
        "count": count,
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "stdev_sample": statistics.stdev(values) if count > 1 else 0.0,
        "minimum": ordered[0],
        "maximum": ordered[-1],
        "p25": quantile(0.25),
        "p75": quantile(0.75),
    }


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation. Returns None when either series does not vary."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    diff_x = [value - mean_x for value in xs]
    diff_y = [value - mean_y for value in ys]
    numerator = sum(left * right for left, right in zip(diff_x, diff_y))
    denominator = math.sqrt(sum(value * value for value in diff_x) * sum(value * value for value in diff_y))
    if denominator == 0:
        return None
    return numerator / denominator


def _month_set(rows: list[dict]) -> set[tuple[int, int]]:
    return {(row["year"], row["month"]) for row in rows}


def complete_years(rows: list[dict]) -> list[int]:
    """Years that contain all twelve calendar months in this table."""
    present = _month_set(rows)
    years = sorted({year for year, _month in present})
    return [year for year in years if all((year, month) in present for month in range(1, 13))]


def _contiguous(months: list[tuple[int, int]]) -> bool:
    if not months:
        return False
    ordered = sorted(set(months))
    year, month = ordered[0]
    for nxt in ordered[1:]:
        if month == 12:
            expected = (year + 1, 1)
        else:
            expected = (year, month + 1)
        if nxt != expected:
            return False
        year, month = nxt
    return True


def validate_tables(monthly: list[dict], inventory: list[dict]) -> dict:
    """Checks used by the EDA and safe to return from a later API."""
    pair_counts: dict[tuple, int] = defaultdict(int)
    blank = 0
    units = set()
    parameters = set()
    for row in monthly:
        pair_counts[(row["power_cell_id"], row["year"], row["month"])] += 1
        if row["allsky_sfc_sw_dwn"] is None:
            blank += 1
        units.add(row["units"])
        parameters.add(row["parameter"])
    months = sorted(_month_set(monthly))
    by_year: dict[int, list[int]] = defaultdict(list)
    for year, month in months:
        by_year[year].append(month)
    full_years = complete_years(monthly)
    partial = []
    for year, year_months in sorted(by_year.items()):
        if year not in full_years:
            partial.append({"year": year, "months": year_months})
    monthly_ids = {row["power_cell_id"] for row in monthly}
    inventory_ids = [row["power_cell_id"] for row in inventory]
    duplicate_pairs = sum(1 for count in pair_counts.values() if count > 1)
    per_cell_counts = defaultdict(int)
    for row in monthly:
        per_cell_counts[row["power_cell_id"]] += 1
    count_values = set(per_cell_counts.values())
    return {
        "monthly_row_count": len(monthly),
        "inventory_row_count": len(inventory),
        "unique_cells_in_monthly": len(monthly_ids),
        "unique_cells_in_inventory": len(set(inventory_ids)),
        "duplicate_inventory_ids": len(inventory_ids) - len(set(inventory_ids)),
        "duplicate_cell_month_pairs": duplicate_pairs,
        "missing_solar_values": blank,
        "units": sorted(units),
        "parameters": sorted(parameters),
        "first_month": f"{months[0][0]:04d}-{months[0][1]:02d}" if months else None,
        "last_month": f"{months[-1][0]:04d}-{months[-1][1]:02d}" if months else None,
        "distinct_year_months": len(months),
        "months_are_contiguous": _contiguous(months),
        "complete_years": full_years,
        "partial_years": partial,
        "cells_missing_from_inventory": sorted(monthly_ids - set(inventory_ids)),
        "inventory_cells_missing_from_monthly": sorted(set(inventory_ids) - monthly_ids),
        "observations_per_cell": sorted(count_values),
        "ids_match": monthly_ids == set(inventory_ids) and len(inventory_ids) == len(set(inventory_ids)),
        "balanced_panel": len(count_values) == 1 and duplicate_pairs == 0 and blank == 0,
    }


def _index_inventory(inventory: list[dict]) -> dict[str, dict]:
    return {row["power_cell_id"]: row for row in inventory}


def location_statistics(monthly: list[dict], inventory: list[dict] | None = None) -> list[dict]:
    """One dictionary per POWER cell.

    mean_complete_years uses only years that have all 12 months.
    mean_partial_2026 uses January–July 2026 when those months are present.
    The partial mean is not an annual mean.
    """
    full_years = set(complete_years(monthly))
    lookup = _index_inventory(inventory or [])
    grouped: dict[str, dict] = {}
    for row in monthly:
        bucket = grouped.setdefault(
            row["power_cell_id"],
            {
                "power_cell_id": row["power_cell_id"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "complete": [],
                "partial_2026": [],
                "all_values": [],
            },
        )
        value = row["allsky_sfc_sw_dwn"]
        bucket["all_values"].append(value)
        if row["year"] in full_years:
            bucket["complete"].append(value)
        elif row["year"] == PARTIAL_YEAR and row["month"] in PARTIAL_MONTHS:
            bucket["partial_2026"].append(value)

    results = []
    for cell_id, bucket in grouped.items():
        info = lookup.get(cell_id, {})
        complete_values = bucket["complete"]
        partial_values = bucket["partial_2026"]
        results.append(
            {
                "power_cell_id": cell_id,
                "latitude": bucket["latitude"],
                "longitude": bucket["longitude"],
                "latitude_band": latitude_band(bucket["latitude"]),
                "api_geometry_elevation": info.get("api_geometry_elevation"),
                "mean_complete_years": statistics.fmean(complete_values) if complete_values else None,
                "complete_year_observation_count": len(complete_values),
                "mean_partial_2026_jan_jul": statistics.fmean(partial_values) if partial_values else None,
                "partial_2026_observation_count": len(partial_values),
                "mean_all_available_months": statistics.fmean(bucket["all_values"]),
                "available_observation_count": len(bucket["all_values"]),
                "minimum_complete_years": min(complete_values) if complete_values else None,
                "maximum_complete_years": max(complete_values) if complete_values else None,
            }
        )
    results.sort(key=lambda item: (item["latitude"], item["longitude"]))
    return results


def rank_locations(
    monthly: list[dict],
    inventory: list[dict] | None = None,
    statistic: str = "mean_complete_years",
) -> list[dict]:
    """Rank cells by a named solar statistic. Rank 1 is the highest value.

    The default statistic is the mean over complete calendar years.
    mean_partial_2026_jan_jul is accepted only when the caller names it,
    because those seven months are not a full year.
    """
    allowed = {
        "mean_complete_years",
        "mean_all_available_months",
        "mean_partial_2026_jan_jul",
        "maximum_complete_years",
    }
    if statistic not in allowed:
        raise ValueError(f"Unknown statistic {statistic!r}. Expected one of {sorted(allowed)}.")
    ranked = []
    for row in location_statistics(monthly, inventory):
        value = row.get(statistic)
        if value is None:
            continue
        ranked.append(dict(row))
    ranked.sort(key=lambda item: (-item[statistic], item["power_cell_id"]))
    for index, row in enumerate(ranked, start=1):
        row["rank"] = index
        row["rank_statistic"] = statistic
        row["rank_note"] = (
            "Mean of monthly ALLSKY_SFC_SW_DWN over complete calendar years only. "
            "2026 is excluded because the table ends in July."
            if statistic == "mean_complete_years"
            else "This statistic is not a full-year mean."
            if statistic == "mean_partial_2026_jan_jul"
            else "See rank_statistic for the value used to order the cells."
        )
    return ranked


def monthly_climatology(monthly: list[dict]) -> list[dict]:
    """Calendar-month means using complete years only."""
    full_years = set(complete_years(monthly))
    by_month: dict[int, list[float]] = defaultdict(list)
    cells: dict[int, set[str]] = defaultdict(set)
    years: dict[int, set[int]] = defaultdict(set)
    for row in monthly:
        if row["year"] not in full_years:
            continue
        by_month[row["month"]].append(row["allsky_sfc_sw_dwn"])
        cells[row["month"]].add(row["power_cell_id"])
        years[row["month"]].add(row["year"])
    summaries = []
    for month in range(1, 13):
        values = by_month[month]
        stats = describe(values)
        stats.update(
            {
                "month": month,
                "cell_count": len(cells[month]),
                "year_count": len(years[month]),
                "years": sorted(years[month]),
                "includes_partial_2026": False,
            }
        )
        summaries.append(stats)
    return summaries


def _complete_season_keys(months_present: set[tuple[int, int]]) -> dict[str, list[int]]:
    """Season labels that have all three of their months somewhere in the table."""
    years = {year for year, _month in months_present}
    found = {name: [] for name in SEASON_ORDER}
    for year in sorted(years):
        for name, season_months in SEASON_MONTHS.items():
            needed = []
            for month in season_months:
                season_year = year - 1 if name == "winter" and month == 12 else year
                needed.append((season_year, month))
            if all(key in months_present for key in needed):
                # A winter stored under `year` uses December of year-1.
                # Skip a winter whose January is outside the table's span.
                if (year, 1) in months_present or name != "winter":
                    if name != "winter" or (year, 1) in months_present:
                        found[name].append(year)
    return found


def seasonal_summary(monthly: list[dict]) -> list[dict]:
    """Means for complete three-month seasons only.

    Winter 1984 is omitted when December 1983 is absent.
    Summer 2026 is omitted when August 2026 is absent.
    """
    present = _month_set(monthly)
    season_years = _complete_season_keys(present)
    buckets: dict[str, list[float]] = {name: [] for name in SEASON_ORDER}
    cell_buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in monthly:
        for name, season_months in SEASON_MONTHS.items():
            if row["month"] not in season_months:
                continue
            label_year = row["year"] + 1 if name == "winter" and row["month"] == 12 else row["year"]
            if label_year not in season_years[name]:
                continue
            if name == "winter" and row["month"] == 12 and row["year"] != label_year - 1:
                continue
            if name == "winter" and row["month"] != 12 and row["year"] != label_year:
                continue
            buckets[name].append(row["allsky_sfc_sw_dwn"])
            cell_buckets[(row["power_cell_id"], name)].append(row["allsky_sfc_sw_dwn"])

    cell_means: dict[str, list[float]] = {name: [] for name in SEASON_ORDER}
    for (_cell, name), values in cell_buckets.items():
        if len(values) == 3 * len(season_years[name]):
            cell_means[name].append(statistics.fmean(values))

    summaries = []
    for name in SEASON_ORDER:
        stats = describe(buckets[name])
        cell_stats = describe(cell_means[name])
        stats.update(
            {
                "season": name,
                "season_years": season_years[name],
                "season_year_count": len(season_years[name]),
                "cell_mean_mean": cell_stats.get("mean"),
                "cell_mean_stdev": cell_stats.get("stdev_sample"),
                "cell_mean_minimum": cell_stats.get("minimum"),
                "cell_mean_maximum": cell_stats.get("maximum"),
                "cell_count": cell_stats.get("count", 0),
                "partial_2026_included": False,
            }
        )
        summaries.append(stats)
    return summaries


def cell_season_means(monthly: list[dict]) -> list[dict]:
    """One complete-season mean per cell, for plots and later API calls."""
    present = _month_set(monthly)
    season_years = _complete_season_keys(present)
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    coords: dict[str, tuple[float, float]] = {}
    for row in monthly:
        coords[row["power_cell_id"]] = (row["latitude"], row["longitude"])
        for name, season_months in SEASON_MONTHS.items():
            if row["month"] not in season_months:
                continue
            label_year = row["year"] + 1 if name == "winter" and row["month"] == 12 else row["year"]
            if label_year not in season_years[name]:
                continue
            buckets[(row["power_cell_id"], name)].append(row["allsky_sfc_sw_dwn"])
    rows = []
    for (cell_id, name), values in buckets.items():
        expected = 3 * len(season_years[name])
        if len(values) != expected:
            continue
        latitude, longitude = coords[cell_id]
        rows.append(
            {
                "power_cell_id": cell_id,
                "latitude": latitude,
                "longitude": longitude,
                "latitude_band": latitude_band(latitude),
                "season": name,
                "mean_allsky_sfc_sw_dwn": statistics.fmean(values),
                "observation_count": len(values),
                "season_year_count": len(season_years[name]),
            }
        )
    return rows


def annual_means(monthly: list[dict]) -> list[dict]:
    """National mean of cell-months for each complete year. 2026 is omitted."""
    full_years = set(complete_years(monthly))
    by_year: dict[int, list[float]] = defaultdict(list)
    cells: dict[int, set[str]] = defaultdict(set)
    sources: dict[int, set[str]] = defaultdict(set)
    for row in monthly:
        if row["year"] not in full_years:
            continue
        by_year[row["year"]].append(row["allsky_sfc_sw_dwn"])
        cells[row["year"]].add(row["power_cell_id"])
        sources[row["year"]].add(row["sources"])
    summaries = []
    for year in sorted(by_year):
        values = by_year[year]
        summaries.append(
            {
                "year": year,
                "mean": statistics.fmean(values),
                "observation_count": len(values),
                "cell_count": len(cells[year]),
                "sources": sorted(sources[year]),
                "complete_year": True,
            }
        )
    return summaries


def band_summary(location_rows: list[dict]) -> list[dict]:
    """Compare cells by the documented latitude bands. One row per cell, then a band mean."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in location_rows:
        if row["mean_complete_years"] is None:
            continue
        grouped[row["latitude_band"]].append(row)
    summaries = []
    for name, low, high in LATITUDE_BANDS:
        members = grouped.get(name, [])
        values = [row["mean_complete_years"] for row in members]
        stats = describe(values)
        stats.update(
            {
                "latitude_band": name,
                "latitude_min": low,
                "latitude_max": high,
                "cell_count": len(members),
                "statistic": "mean_complete_years",
            }
        )
        summaries.append(stats)
    return summaries


def correlations(location_rows: list[dict], annual: list[dict]) -> list[dict]:
    """Cell-level correlations, plus the complete-year national mean against year.

    Monthly rows are not treated as independent samples.
    """
    usable = [row for row in location_rows if row["mean_complete_years"] is not None]
    solar = [row["mean_complete_years"] for row in usable]
    results = [
        {
            "x": "latitude",
            "y": "mean_complete_years",
            "n": len(usable),
            "unit_of_analysis": "POWER cell",
            "pearson_r": pearson([row["latitude"] for row in usable], solar),
        },
        {
            "x": "longitude",
            "y": "mean_complete_years",
            "n": len(usable),
            "unit_of_analysis": "POWER cell",
            "pearson_r": pearson([row["longitude"] for row in usable], solar),
        },
    ]
    with_elevation = [row for row in usable if row["api_geometry_elevation"] is not None]
    results.append(
        {
            "x": "api_geometry_elevation",
            "y": "mean_complete_years",
            "n": len(with_elevation),
            "unit_of_analysis": "POWER cell",
            "pearson_r": pearson(
                [row["api_geometry_elevation"] for row in with_elevation],
                [row["mean_complete_years"] for row in with_elevation],
            ),
            "note": "The inventory stores the third POWER geometry coordinate. The API parameter block did not state its unit.",
        }
    )
    results.append(
        {
            "x": "year",
            "y": "national_annual_mean",
            "n": len(annual),
            "unit_of_analysis": "complete calendar year",
            "pearson_r": pearson([float(row["year"]) for row in annual], [row["mean"] for row in annual]),
            "note": "1984–2000 and 2001–2025 come from different POWER source labels (SRB and SYN1DEG). The correlation mixes those archives.",
        }
    )
    return results


def source_period_means(annual: list[dict]) -> list[dict]:
    groups = (("SRB", 1984, 2000), ("SYN1DEG", 2001, 2025))
    summaries = []
    for label, start, end in groups:
        values = [row["mean"] for row in annual if start <= row["year"] <= end]
        stats = describe(values)
        stats.update({"sources": label, "year_min": start, "year_max": end, "complete_years_only": True})
        summaries.append(stats)
    return summaries


def period_mean(
    monthly: list[dict],
    *,
    years: set[int] | None = None,
    months: tuple[int, ...] | None = None,
) -> dict:
    """Mean of the rows that fall in the requested years and months."""
    values = []
    cells = set()
    for row in monthly:
        if years is not None and row["year"] not in years:
            continue
        if months is not None and row["month"] not in months:
            continue
        values.append(row["allsky_sfc_sw_dwn"])
        cells.add(row["power_cell_id"])
    stats = describe(values)
    stats["cell_count"] = len(cells)
    return stats


def round_number(value, digits: int = 4):
    if isinstance(value, float):
        return round(value, digits)
    return value
