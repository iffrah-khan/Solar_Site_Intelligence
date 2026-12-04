"""Solar-resource screening for native NASA POWER cells.

Ranks and profiles use ALLSKY_SFC_SW_DWN only. A rank is not a solar-farm
suitability score: slope, land cover, and road access are not in this module.

The processed CSV files are read and never written.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path

from solar_site.power_analysis import (
    SEASON_ORDER,
    UNITS,
    cell_season_means,
    complete_years,
    load_inventory,
    load_monthly,
    monthly_climatology,
    rank_locations,
    seasonal_summary,
    validate_tables,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MONTHLY = ROOT / "data" / "processed" / "solar_monthly.csv"
DEFAULT_INVENTORY = ROOT / "data" / "processed" / "power_cell_inventory.csv"

MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

VARIABILITY_NAME = "interannual_coefficient_of_variation"
VARIABILITY_FORMULA = (
    "For one cell, compute the mean of the 12 monthly ALLSKY_SFC_SW_DWN values "
    "in each complete calendar year (1984–2025; 2026 is excluded because it ends in July). "
    "The indicator is the sample standard deviation of those annual means divided by "
    "the mean of those annual means. A smaller value means the year-to-year level "
    "changes less. The within-year seasonal cycle is not treated as inconsistency. "
    "This is a solar-resource statistic, not a suitability score."
)

SCREENING_DISCLAIMER = (
    "This rank orders cells by average all-sky surface shortwave irradiance. "
    "It is not a solar-farm suitability score. Slope, land cover, and road access are not included."
)


class ScreeningError(ValueError):
    """A location id or a comparison request that the inventory cannot answer."""


class ScreeningIndex:
    """In-memory solar-resource index built from the processed tables."""

    def __init__(self, monthly: list[dict], inventory: list[dict]):
        self.validation = validate_tables(monthly, inventory)
        if not self.validation["balanced_panel"] or not self.validation["ids_match"]:
            raise ScreeningError(
                "The monthly table and the cell inventory do not form a balanced panel. "
                "Screening was not built from an inconsistent extract."
            )
        self.units = self.validation["units"][0] if self.validation["units"] else UNITS
        self.parameter = self.validation["parameters"][0] if self.validation["parameters"] else "ALLSKY_SFC_SW_DWN"
        self._monthly = monthly
        self._full_years = complete_years(monthly)
        self._ranked = rank_locations(monthly, inventory, "mean_complete_years")
        self._by_id = {row["power_cell_id"]: row for row in self._ranked}
        self._monthly_means = _monthly_means_by_cell(monthly, set(self._full_years))
        self._variability = _interannual_cv_by_cell(monthly, set(self._full_years))
        self._seasons = _seasons_by_cell(cell_season_means(monthly))
        self._national_months = monthly_climatology(monthly)
        self._national_seasons = seasonal_summary(monthly)
        self._lookup = {row["power_cell_id"].lower(): row["power_cell_id"] for row in self._ranked}

    @classmethod
    def load(
        cls,
        monthly_path: Path | None = None,
        inventory_path: Path | None = None,
    ) -> "ScreeningIndex":
        monthly_path = Path(monthly_path) if monthly_path else DEFAULT_MONTHLY
        inventory_path = Path(inventory_path) if inventory_path else DEFAULT_INVENTORY
        return cls(load_monthly(monthly_path), load_inventory(inventory_path))

    def overview(self) -> dict:
        means = [row["mean_complete_years"] for row in self._ranked]
        full_years = self.validation["complete_years"]
        return {
            "cell_count": len(self._ranked),
            "monthly_row_count": self.validation["monthly_row_count"],
            "parameter": self.parameter,
            "units": self.units,
            "complete_year_start": full_years[0],
            "complete_year_end": full_years[-1],
            "complete_year_count": len(full_years),
            "partial_years": self.validation["partial_years"],
            "national_mean_complete_years": statistics.fmean(means),
            "native_spacing_deg": 1,
            "rank_statistic": "mean_complete_years",
            "rank_note": self._ranked[0]["rank_note"],
            "disclaimer": SCREENING_DISCLAIMER,
            "variability_name": VARIABILITY_NAME,
            "variability_formula": VARIABILITY_FORMULA,
            "monthly_means": [
                {
                    "month": row["month"],
                    "month_name": MONTH_NAMES[row["month"] - 1],
                    "mean": row["mean"],
                }
                for row in self._national_months
            ],
            "seasonal_means": [
                {
                    "season": row["season"],
                    "mean": row["cell_mean_mean"],
                    "season_year_count": row["season_year_count"],
                }
                for row in self._national_seasons
            ],
        }

    def ranked_locations(self) -> list[dict]:
        """Cells ordered by complete-year mean irradiance. Rank 1 is the highest."""
        table = []
        for row in self._ranked:
            table.append(self._public_row(row))
        return table

    def location_profile(self, power_cell_id: str) -> dict:
        canonical = self._resolve(power_cell_id)
        row = self._by_id[canonical]
        profile = self._public_row(row)
        profile["monthly_means"] = self._monthly_means[canonical]
        profile["seasonal_means"] = self._seasons[canonical]
        profile["variability_name"] = VARIABILITY_NAME
        profile["variability_formula"] = VARIABILITY_FORMULA
        profile["disclaimer"] = SCREENING_DISCLAIMER
        profile["partial_2026_note"] = (
            "mean_partial_2026_jan_jul covers January–July 2026 only. "
            "It is not an annual mean and it is not used for the rank."
        )
        return profile

    def compare(self, first_id: str, second_id: str) -> dict:
        first = self.location_profile(first_id)
        second = self.location_profile(second_id)
        if first["power_cell_id"] == second["power_cell_id"]:
            raise ScreeningError("Choose two different location IDs.")
        return {
            "location_a": first,
            "location_b": second,
            "mean_difference_a_minus_b": first["mean_complete_years"] - second["mean_complete_years"],
            "units": self.units,
            "note": (
                "The difference is location A's complete-year mean minus location B's. "
                "It is an irradiance difference, not a suitability margin."
            ),
        }

    def _resolve(self, power_cell_id: str) -> str:
        if power_cell_id is None or str(power_cell_id).strip() == "":
            raise ScreeningError("Enter a location ID such as PWR_24.5_67.5.")
        key = str(power_cell_id).strip()
        if key in self._by_id:
            return key
        folded = self._lookup.get(key.lower())
        if folded:
            return folded
        raise ScreeningError(
            f"No POWER cell with id {key!r}. "
            f"IDs look like PWR_24.5_67.5. The inventory has {len(self._by_id)} cells."
        )

    def _public_row(self, row: dict) -> dict:
        cell_id = row["power_cell_id"]
        variability = self._variability[cell_id]
        return {
            "rank": row["rank"],
            "power_cell_id": cell_id,
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "latitude_band": row["latitude_band"],
            "mean_complete_years": row["mean_complete_years"],
            "complete_year_observation_count": row["complete_year_observation_count"],
            "complete_year_count": len(self._full_years),
            "interannual_coefficient_of_variation": variability["value"],
            "interannual_year_count": variability["year_count"],
            "mean_partial_2026_jan_jul": row["mean_partial_2026_jan_jul"],
            "units": self.units,
            "parameter": self.parameter,
            "rank_statistic": row["rank_statistic"],
            "cell_count": len(self._ranked),
        }


def _monthly_means_by_cell(monthly: list[dict], full_years: set[int]) -> dict[str, list[dict]]:
    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in monthly:
        if row["year"] not in full_years:
            continue
        grouped[row["power_cell_id"]][row["month"]].append(row["allsky_sfc_sw_dwn"])
    result = {}
    for cell_id, by_month in grouped.items():
        result[cell_id] = [
            {
                "month": month,
                "month_name": MONTH_NAMES[month - 1],
                "mean": statistics.fmean(by_month[month]),
                "year_count": len(by_month[month]),
            }
            for month in range(1, 13)
        ]
    return result


def _interannual_cv_by_cell(monthly: list[dict], full_years: set[int]) -> dict[str, dict]:
    """Sample CV of annual means. See VARIABILITY_FORMULA."""
    by_cell_year: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in monthly:
        if row["year"] not in full_years:
            continue
        by_cell_year[row["power_cell_id"]][row["year"]].append(row["allsky_sfc_sw_dwn"])
    result = {}
    for cell_id, by_year in by_cell_year.items():
        annual = [statistics.fmean(values) for values in by_year.values() if len(values) == 12]
        mean_level = statistics.fmean(annual)
        spread = statistics.stdev(annual) if len(annual) > 1 else 0.0
        result[cell_id] = {
            "value": spread / mean_level if mean_level else None,
            "year_count": len(annual),
        }
    return result


def _seasons_by_cell(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        grouped[row["power_cell_id"]][row["season"]] = {
            "season": row["season"],
            "mean": row["mean_allsky_sfc_sw_dwn"],
            "season_year_count": row["season_year_count"],
            "observation_count": row["observation_count"],
        }
    ordered = {}
    for cell_id, seasons in grouped.items():
        ordered[cell_id] = [seasons[name] for name in SEASON_ORDER if name in seasons]
    return ordered
