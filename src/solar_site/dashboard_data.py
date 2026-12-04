"""Load saved screening tables for the dashboard. No scores are recomputed."""

from __future__ import annotations

from pathlib import Path

import math

import numpy as np
import pandas as pd
import streamlit as st

from solar_site.dashboard_theme import HIGH_RGB, LOW_RGB, MEDIUM_RGB
from solar_site.power_analysis import latitude_band
from solar_site.site_screening import ROOT

SCORES_PATH = ROOT / "outputs" / "mcda" / "pakistan_mcda_scores.csv"
AUDIT_PATH = ROOT / "outputs" / "mcda" / "pakistan_mcda_audit.csv"
CATEGORY_PATH = ROOT / "outputs" / "mcda" / "pakistan_mcda_category_summary.csv"
SENSITIVITY_PATH = ROOT / "outputs" / "mcda" / "pakistan_mcda_sensitivity.csv"
FEATURES_PATH = ROOT / "data" / "processed" / "integration" / "pakistan_candidate_features.csv"
BOUNDARY_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0.geojson"

CELL_M = 5_000.0
ALBERS = (
    "+proj=aea +lat_1=26 +lat_2=35 +lat_0=30 +lon_0=69 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
)
_A = 6_378_137.0
_E2 = (1 / 298.257223563) * (2 - 1 / 298.257223563)
_E = math.sqrt(_E2)


def _albers_q(phi):
    sine = np.sin(phi)
    return (1 - _E2) * (
        sine / (1 - _E2 * sine * sine)
        - (1 / (2 * _E)) * np.log((1 - _E * sine) / (1 + _E * sine))
    )


def _albers_m(phi):
    return np.cos(phi) / np.sqrt(1 - _E2 * np.sin(phi) ** 2)


_LAT1 = math.radians(26.0)
_LAT2 = math.radians(35.0)
_LAT0 = math.radians(30.0)
_LON0 = math.radians(69.0)
_M1 = float(_albers_m(_LAT1))
_M2 = float(_albers_m(_LAT2))
_Q0 = float(_albers_q(_LAT0))
_Q1 = float(_albers_q(_LAT1))
_Q2 = float(_albers_q(_LAT2))
_N = (_M1 * _M1 - _M2 * _M2) / (_Q2 - _Q1)
_C = _M1 * _M1 + _N * _Q1
_RHO0 = _A * math.sqrt(_C - _N * _Q0) / _N


def _inverse_albers(x_coord, y_coord):
    """Lon/lat of the Albers string above. Same result as rasterio on this grid."""
    x_coord = np.asarray(x_coord, dtype=float)
    y_coord = np.asarray(y_coord, dtype=float)
    northing = _RHO0 - y_coord
    radius = np.hypot(x_coord, northing)
    theta = np.arctan2(x_coord, northing)
    q_value = (_C - (radius * radius * _N * _N) / (_A * _A)) / _N
    phi = np.arcsin(np.clip(q_value / 2.0, -1.0, 1.0))
    for _ in range(12):
        sine = np.sin(phi)
        phi = phi + ((1 - _E2 * sine * sine) ** 2) / (2 * np.cos(phi)) * (
            q_value / (1 - _E2)
            - sine / (1 - _E2 * sine * sine)
            + (1 / (2 * _E)) * np.log((1 - _E * sine) / (1 + _E * sine))
        )
    return np.degrees(_LON0 + theta / _N), np.degrees(phi)
SCORE_COLUMNS = (
    "candidate_id",
    "grid_ix",
    "grid_iy",
    "center_longitude",
    "center_latitude",
    "included_area_km2",
    "boundary_cell",
    "power_cell_id",
    "solar_mean_complete_years",
    "slope_percent_below_10deg",
    "slope_mean_deg",
    "terrain_valid_coverage_percent",
    "dist_major_m",
    "dist_primary_m",
    "dist_secondary_m",
    "dist_tertiary_m",
    "solar_score",
    "terrain_score",
    "landcover_score",
    "road_score",
    "mcda_score_w0",
    "mcda_score_w1",
    "mcda_score_w2",
    "mcda_score_w3",
    "rank_w0",
    "suitability_category",
    "high_excluded_landcover",
    "incomplete_terrain",
    "low_terrain_coverage",
)
LANDCOVER_COLUMNS = (
    "candidate_id",
    "lc_10_tree_proportion",
    "lc_20_shrub_proportion",
    "lc_30_grass_proportion",
    "lc_40_crop_proportion",
    "lc_50_built_proportion",
    "lc_60_bare_proportion",
    "lc_70_snow_proportion",
    "lc_80_water_proportion",
    "lc_90_wetland_proportion",
    "lc_95_mangrove_proportion",
    "lc_100_moss_proportion",
)
LANDCOVER_LABELS = {
    "lc_10_tree_proportion": "Tree",
    "lc_20_shrub_proportion": "Shrub",
    "lc_30_grass_proportion": "Grass",
    "lc_40_crop_proportion": "Crop",
    "lc_50_built_proportion": "Built",
    "lc_60_bare_proportion": "Bare or sparse",
    "lc_70_snow_proportion": "Snow or ice",
    "lc_80_water_proportion": "Water",
    "lc_90_wetland_proportion": "Wetland",
    "lc_95_mangrove_proportion": "Mangrove",
    "lc_100_moss_proportion": "Moss",
}
CATEGORY_COLOR = {"High": HIGH_RGB, "Medium": MEDIUM_RGB, "Low": LOW_RGB}


def _mtime(path: Path) -> int:
    return path.stat().st_mtime_ns if path.is_file() else 0


@st.cache_data(show_spinner=False)
def _read_csv(path_str: str, modified_ns: int, usecols: tuple[str, ...] | None) -> pd.DataFrame:
    del modified_ns
    return pd.read_csv(path_str, usecols=list(usecols) if usecols else None)


def read_table(path: Path, usecols: tuple[str, ...] | None = None) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    return _read_csv(str(path.resolve()), _mtime(path), usecols)


def _ramp(values: pd.Series, start: tuple[int, int, int], end: tuple[int, int, int]) -> list[list[int]]:
    finite = values[np.isfinite(values.to_numpy(dtype=float))]
    if finite.empty:
        return [[90, 122, 158, 160] for _ in range(len(values))]
    low = float(finite.min())
    high = float(finite.max())
    span = high - low
    colors = []
    for value in values.to_numpy(dtype=float):
        if not np.isfinite(value):
            colors.append([0, 0, 0, 0])
            continue
        blend = 0.0 if span == 0 else (float(value) - low) / span
        blend = min(1.0, max(0.0, blend))
        colors.append(
            [
                int(start[0] + blend * (end[0] - start[0])),
                int(start[1] + blend * (end[1] - start[1])),
                int(start[2] + blend * (end[2] - start[2])),
                186,
            ]
        )
    return colors


def squares_for(frame: pd.DataFrame) -> list[list[list[list[float]]]]:
    """True 5 km Albers cells. Call this only for a filtered subset."""
    return _squares(frame["grid_ix"].to_numpy(dtype=float), frame["grid_iy"].to_numpy(dtype=float))


def _squares(ix: np.ndarray, iy: np.ndarray) -> list[list[list[list[float]]]]:
    x_coord = np.column_stack((ix * CELL_M, (ix + 1) * CELL_M, (ix + 1) * CELL_M, ix * CELL_M))
    y_coord = np.column_stack((iy * CELL_M, iy * CELL_M, (iy + 1) * CELL_M, (iy + 1) * CELL_M))
    longitude, latitude = _inverse_albers(x_coord.ravel(), y_coord.ravel())
    longitude = np.asarray(longitude, dtype=float).reshape(-1, 4)
    latitude = np.asarray(latitude, dtype=float).reshape(-1, 4)
    polygons = []
    for row in range(len(ix)):
        ring = [[float(longitude[row, corner]), float(latitude[row, corner])] for corner in range(4)]
        ring.append(ring[0])
        polygons.append([ring])
    return polygons


def _km(value) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)) or pd.isna(value):
        return "not available"
    return f"{float(value) / 1000:.1f} km"


def _candidate_tips(frame: pd.DataFrame) -> pd.DataFrame:
    tips = frame.copy()
    titles = []
    subtitles = []
    lines = []
    for row in tips.itertuples(index=False):
        slope = "not available" if pd.isna(row.slope_mean_deg) else f"{float(row.slope_mean_deg):.2f}° mean slope"
        below = "not available" if pd.isna(row.slope_percent_below_10deg) else f"{float(row.slope_percent_below_10deg):.1f}% of slope samples below 10°"
        titles.append(str(row.candidate_id))
        subtitles.append(f"{row.suitability_category} · W0 {float(row.mcda_score_w0):.2f} · rank {int(row.rank_w0)}")
        lines.append(
            (
                f"Inherited solar {float(row.solar_mean_complete_years):.3f} kWh/m²/day from {row.power_cell_id}",
                f"{slope}; {below}",
                f"OSM road score {float(row.road_score):.3f}; major road {_km(row.dist_major_m)}",
            )
        )
    tips["title"] = titles
    tips["subtitle"] = subtitles
    tips["line1"] = [item[0] for item in lines]
    tips["line2"] = [item[1] for item in lines]
    tips["line3"] = [item[2] for item in lines]
    return tips


@st.cache_data(show_spinner=False)
def load_candidates(modified_ns: int) -> pd.DataFrame:
    del modified_ns
    frame = pd.read_csv(SCORES_PATH, usecols=list(SCORE_COLUMNS))
    frame["latitude_band"] = frame["center_latitude"].map(latitude_band)
    frame["color_category"] = [CATEGORY_COLOR.get(str(value), LOW_RGB) for value in frame["suitability_category"]]
    frame["color_slope"] = _ramp(frame["slope_mean_deg"], (145, 175, 146), (117, 183, 122))
    frame["color_road"] = _ramp(frame["road_score"], (145, 175, 146), (245, 168, 35))
    return _candidate_tips(frame)


def candidate_frame() -> pd.DataFrame | None:
    if not SCORES_PATH.is_file():
        return None
    return load_candidates(_mtime(SCORES_PATH))


def filter_candidates(
    frame: pd.DataFrame,
    categories: list[str],
    bands: list[str],
    score_min: float,
    score_max: float,
) -> pd.DataFrame:
    view = frame[frame["suitability_category"].isin(categories)]
    view = view[view["latitude_band"].isin(bands)]
    view = view[view["mcda_score_w0"].between(float(score_min), float(score_max), inclusive="both")]
    return view


@st.cache_data(show_spinner=False)
def load_landcover(modified_ns: int) -> pd.DataFrame:
    del modified_ns
    return pd.read_csv(FEATURES_PATH, usecols=list(LANDCOVER_COLUMNS))


def landcover_table() -> pd.DataFrame | None:
    if not FEATURES_PATH.is_file():
        return None
    return load_landcover(_mtime(FEATURES_PATH))


def candidate_count() -> int | None:
    if not FEATURES_PATH.is_file():
        return None
    frame = _read_csv(str(FEATURES_PATH.resolve()), _mtime(FEATURES_PATH), ("candidate_id",))
    return int(len(frame))


@st.cache_data(show_spinner=False)
def load_boundary(modified_ns: int):
    del modified_ns
    import json

    return json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))


def boundary_geojson():
    if not BOUNDARY_PATH.is_file():
        return None
    return load_boundary(_mtime(BOUNDARY_PATH))


def category_summary() -> pd.DataFrame | None:
    return read_table(CATEGORY_PATH)


def audit_summary() -> dict | None:
    frame = read_table(AUDIT_PATH, ("status", "in_primary_ranking"))
    if frame is None:
        return None
    counts = frame["status"].value_counts(dropna=False).to_dict()
    return {"rows": int(len(frame)), "by_status": {str(key): int(value) for key, value in counts.items()}}


@st.cache_data(show_spinner=False)
def sensitivity_summary(modified_ns: int) -> dict:
    del modified_ns
    frame = pd.read_csv(
        SENSITIVITY_PATH,
        usecols=[
            "category_changed_bare60",
            "w0_score_change_bare60",
            "incomplete_terrain",
            "in_ranking_excluding_low_coverage",
        ],
    )
    changed = frame["category_changed_bare60"]
    if changed.dtype == object:
        changed = changed.astype(str).str.lower().isin(["true", "1", "yes"])
    incomplete = frame["incomplete_terrain"]
    if incomplete.dtype == object:
        incomplete = incomplete.astype(str).str.lower().isin(["true", "1", "yes"])
    kept = frame["in_ranking_excluding_low_coverage"]
    if kept.dtype == object:
        kept = kept.astype(str).str.lower().isin(["true", "1", "yes"])
    return {
        "rows": int(len(frame)),
        "bare60_category_changes": int(changed.sum()),
        "bare60_mean_score_change": float(frame["w0_score_change_bare60"].mean()),
        "incomplete_terrain": int(incomplete.sum()),
        "removed_when_low_coverage_excluded": int((~kept).sum()),
    }


def sensitivity_figures() -> dict | None:
    if not SENSITIVITY_PATH.is_file():
        return None
    return sensitivity_summary(_mtime(SENSITIVITY_PATH))


def power_squares(ranked: list[dict]) -> pd.DataFrame:
    """1° footprints around API centres. Spacing comes from the inventory, not from the 5 km grid."""
    rows = []
    means = [float(row["mean_complete_years"]) for row in ranked]
    low = min(means) if means else 0.0
    high = max(means) if means else 1.0
    span = high - low
    for row in ranked:
        latitude = float(row["latitude"])
        longitude = float(row["longitude"])
        ring = [
            [longitude - 0.5, latitude - 0.5],
            [longitude + 0.5, latitude - 0.5],
            [longitude + 0.5, latitude + 0.5],
            [longitude - 0.5, latitude + 0.5],
        ]
        ring.append(ring[0])
        mean = float(row["mean_complete_years"])
        blend = 0.0 if span == 0 else (mean - low) / span
        color = [
            int(17 + blend * (245 - 17)),
            int(72 + blend * (168 - 72)),
            int(95 + blend * (35 - 95)),
            176,
        ]
        rows.append(
            {
                "power_cell_id": row["power_cell_id"],
                "polygon": [ring],
                "fill_color": color,
                "title": row["power_cell_id"],
                "subtitle": f"Native 1° POWER cell · rank {row['rank']} of {row['cell_count']}",
                "line1": f"Complete-year mean {mean:.3f} kWh/m²/day",
                "line2": f"{row['latitude_band']} band · {latitude:.1f}°N, {longitude:.1f}°E",
                "line3": "This square is the native POWER cell, not a 5 km candidate.",
                "mean_complete_years": mean,
                "rank": int(row["rank"]),
                "latitude_band": row["latitude_band"],
            }
        )
    return pd.DataFrame(rows)
