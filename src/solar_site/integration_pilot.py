"""Pilot the 5 km candidate grid on two small windows.

The grid is an aggregation layer. NASA POWER stays on its native 1 degree
cells. This script does not write a national table, a suitability score, or
a new raster. Source files are opened read-only.

    .venv\\Scripts\\python.exe src\\solar_site\\integration_pilot.py
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds

from osm_roads import BOUNDARY, INSIDE, BoundaryGrid
from power_analysis import load_inventory, load_monthly, location_statistics
from srtm_slope import WGS84_A, WGS84_E2, ground_spacing_m


ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0.geojson"
ELEV_PATH = ROOT / "data" / "processed" / "srtm" / "srtmgl3_pakistan_clip.tif"
SLOPE_PATH = ROOT / "data" / "processed" / "srtm" / "srtmgl3_pakistan_slope.tif"
WC_DIR = ROOT / "data" / "raw" / "worldcover" / "esa_worldcover_2021_v200" / "map"
ROADS_PATH = ROOT / "data" / "processed" / "osm" / "pakistan_vehicle_roads.geojsonl"
MONTHLY_PATH = ROOT / "data" / "processed" / "solar_monthly.csv"
INVENTORY_PATH = ROOT / "data" / "processed" / "power_cell_inventory.csv"
OUT_DIR = ROOT / "data" / "interim" / "integration"
CANDIDATE_PATH = OUT_DIR / "pilot_candidates.csv"
SUMMARY_PATH = OUT_DIR / "pilot_summary.json"

CELL_M = 5_000.0
SEARCH_RADIUS_M = 30_000.0
ROAD_MARGIN_DEG = 0.45
ELEV_NODATA = -32768
SLOPE_NODATA = -9999.0
WC_SPACING = 1.0 / 12000.0
SRTM_SPACING = 1.0 / 1200.0

# Albers equal-area conic for Pakistan. Standard parallels sit near one sixth
# and five sixths of the ADM0 latitude span. Central meridian is 69E.
LAT_1 = 26.0
LAT_2 = 35.0
LAT_0 = 30.0
LON_0 = 69.0
PROJ_STRING = (
    "+proj=aea +lat_1=26 +lat_2=35 +lat_0=30 +lon_0=69 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
)

CLASS_CODES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)
CLASS_FIELDS = {
    10: "lc_10_tree_proportion",
    20: "lc_20_shrub_proportion",
    30: "lc_30_grass_proportion",
    40: "lc_40_crop_proportion",
    50: "lc_50_built_proportion",
    60: "lc_60_bare_proportion",
    70: "lc_70_snow_proportion",
    80: "lc_80_water_proportion",
    90: "lc_90_wetland_proportion",
    95: "lc_95_mangrove_proportion",
    100: "lc_100_moss_proportion",
}
ROAD_GROUPS = {
    "major": {"motorway", "trunk", "motorway_link", "trunk_link"},
    "primary": {"primary", "primary_link"},
    "secondary": {"secondary", "secondary_link"},
    "tertiary": {"tertiary", "tertiary_link"},
    "local": {"unclassified", "residential", "living_street", "service", "road"},
    "track": {"track"},
}
HIGHWAY_GROUP = {name: group for group, names in ROAD_GROUPS.items() for name in names}

WINDOWS = (
    {"pilot_window": "interior_power_edge", "west": 66.90, "east": 67.15, "south": 29.90, "north": 30.15},
    {"pilot_window": "karachi_coast", "west": 67.00, "east": 67.12, "south": 24.72, "north": 24.88},
)

_E = math.sqrt(WGS84_E2)
_LON0 = math.radians(LON_0)
_M1 = None
_Q1 = None
_N = None
_C = None
_RHO0 = None


def _q(phi: np.ndarray) -> np.ndarray:
    sine = np.sin(phi)
    return (1.0 - WGS84_E2) * (
        sine / (1.0 - WGS84_E2 * sine * sine)
        - (1.0 / (2.0 * _E)) * np.log((1.0 - _E * sine) / (1.0 + _E * sine))
    )


def _m(phi: float) -> float:
    sine = math.sin(phi)
    return math.cos(phi) / math.sqrt(1.0 - WGS84_E2 * sine * sine)


def _prepare_albers() -> None:
    global _N, _C, _RHO0
    phi1 = math.radians(LAT_1)
    phi2 = math.radians(LAT_2)
    phi0 = math.radians(LAT_0)
    q1 = float(_q(np.asarray(phi1)))
    q2 = float(_q(np.asarray(phi2)))
    q0 = float(_q(np.asarray(phi0)))
    m1 = _m(phi1)
    m2 = _m(phi2)
    _N = (m1 * m1 - m2 * m2) / (q2 - q1)
    _C = m1 * m1 + _N * q1
    _RHO0 = WGS84_A * math.sqrt(_C - _N * q0) / _N


def forward(longitude, latitude):
    phi = np.radians(np.asarray(latitude, dtype=np.float64))
    lam = np.radians(np.asarray(longitude, dtype=np.float64))
    rho = WGS84_A * np.sqrt(_C - _N * _q(phi)) / _N
    theta = _N * (lam - _LON0)
    return rho * np.sin(theta), _RHO0 - rho * np.cos(theta)


def inverse(x, y):
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    rho = np.hypot(x_arr, _RHO0 - y_arr)
    theta = np.arctan2(x_arr, _RHO0 - y_arr)
    q_value = (_C - (rho * _N / WGS84_A) ** 2) / _N
    phi = np.arcsin(np.clip(q_value / 2.0, -1.0, 1.0))
    for _ in range(25):
        sine = np.sin(phi)
        cosine = np.cos(phi)
        correction = ((1.0 - WGS84_E2 * sine * sine) ** 2 / (2.0 * cosine)) * (
            q_value / (1.0 - WGS84_E2)
            - sine / (1.0 - WGS84_E2 * sine * sine)
            + (1.0 / (2.0 * _E)) * np.log((1.0 - _E * sine) / (1.0 + _E * sine))
        )
        phi = phi + correction
        if float(np.max(np.abs(correction))) < 1e-13:
            break
    return np.degrees(theta / _N + _LON0), np.degrees(phi)


def parent_power(longitude: float, latitude: float) -> tuple[str, float, float]:
    """Native 1 degree cell. Edges belong to the cell on the east or north."""
    cell_lon = math.floor(longitude) + 0.5
    cell_lat = math.floor(latitude) + 0.5
    return f"PWR_{cell_lat:.1f}_{cell_lon:.1f}", cell_lat, cell_lon


def source_sizes() -> dict[str, int]:
    paths = [
        MONTHLY_PATH,
        INVENTORY_PATH,
        ELEV_PATH,
        SLOPE_PATH,
        ROADS_PATH,
        BOUNDARY_PATH,
    ]
    paths.extend(sorted(WC_DIR.glob("*.tif")))
    return {path.relative_to(ROOT).as_posix(): path.stat().st_size for path in paths}


def select_cells() -> dict[tuple[int, int], str]:
    chosen: dict[tuple[int, int], str] = {}
    for window in WINDOWS:
        longitudes = np.linspace(window["west"], window["east"], 40, endpoint=False)
        latitudes = np.linspace(window["south"], window["north"], 40, endpoint=False)
        lon, lat = np.meshgrid(longitudes, latitudes)
        x_coord, y_coord = forward(lon, lat)
        ix = np.floor(x_coord / CELL_M).astype(np.int32)
        iy = np.floor(y_coord / CELL_M).astype(np.int32)
        for cell_ix, cell_iy in zip(ix.ravel(), iy.ravel()):
            center_x = (int(cell_ix) + 0.5) * CELL_M
            center_y = (int(cell_iy) + 0.5) * CELL_M
            center_lon, center_lat = inverse(center_x, center_y)
            if (
                window["west"] <= float(center_lon) < window["east"]
                and window["south"] <= float(center_lat) < window["north"]
            ):
                chosen[(int(cell_ix), int(cell_iy))] = window["pilot_window"]
    return chosen


def inside_mask(grid: BoundaryGrid, longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    column = np.floor((longitude - grid.origin_lon) / 0.05).astype(np.int32)
    row = np.floor((latitude - grid.origin_lat) / 0.05).astype(np.int32)
    valid = (row >= 0) & (column >= 0) & (row < grid.n_lat) & (column < grid.n_lon)
    status = np.full(longitude.shape, 0, dtype=np.uint8)
    status[valid] = grid.status[row[valid], column[valid]]
    inside = status == INSIDE
    boundary = np.flatnonzero(status.ravel() == BOUNDARY)
    if boundary.size:
        flat_lon = longitude.ravel()
        flat_lat = latitude.ravel()
        flat_inside = inside.ravel()
        order = np.argsort(flat_lat[boundary], kind="mergesort")
        ordered = boundary[order]
        ordered_lat = flat_lat[ordered]
        split = np.flatnonzero(np.diff(ordered_lat) > 1e-10) + 1
        for group in np.split(ordered, split):
            latitude_value = float(flat_lat[group[0]])
            crossings = grid.crossings(latitude_value)
            east = crossings.size - np.searchsorted(crossings, flat_lon[group], side="right")
            flat_inside[group] = (east & 1) == 1
    return inside


def accumulate_rasters(cells: dict[tuple[int, int], str], grid: BoundaryGrid) -> dict[tuple[int, int], dict]:
    keys = list(cells)
    ix_values = [key[0] for key in keys]
    iy_values = [key[1] for key in keys]
    ix_min, ix_max = min(ix_values), max(ix_values)
    iy_min, iy_max = min(iy_values), max(iy_values)
    lookup = np.full((iy_max - iy_min + 1, ix_max - ix_min + 1), -1, dtype=np.int32)
    for dense, key in enumerate(keys):
        lookup[key[1] - iy_min, key[0] - ix_min] = dense
    count = len(keys)
    wc_area = np.zeros((count, 256), dtype=np.float64)
    slope_area = np.zeros(count, dtype=np.float64)
    slope_sum = np.zeros(count, dtype=np.float64)
    slope_below = np.zeros((count, 3), dtype=np.float64)
    slope_nodata_area = np.zeros(count, dtype=np.float64)
    slope_values: list[list[float]] = [[] for _ in range(count)]
    elev_area = np.zeros(count, dtype=np.float64)
    elev_sum = np.zeros(count, dtype=np.float64)
    elev_min = np.full(count, np.inf)
    elev_max = np.full(count, -np.inf)
    analysis_x = np.zeros(count, dtype=np.float64)
    analysis_y = np.zeros(count, dtype=np.float64)
    analysis_w = np.zeros(count, dtype=np.float64)

    def consume(dataset, kind: str, window: dict) -> None:
        left, bottom, right, top = dataset.bounds
        west = max(window["west"] - 0.02, left)
        east = min(window["east"] + 0.02, right)
        south = max(window["south"] - 0.02, bottom)
        north = min(window["north"] + 0.02, top)
        if west >= east or south >= north:
            return
        read_window = from_bounds(west, south, east, north, dataset.transform)
        read_window = read_window.round_offsets().round_lengths()
        read_window = read_window.intersection(rasterio.windows.Window(0, 0, dataset.width, dataset.height))
        if read_window.width <= 0 or read_window.height <= 0:
            return
        values = dataset.read(1, window=read_window)
        rows = np.arange(read_window.row_off, read_window.row_off + read_window.height)
        cols = np.arange(read_window.col_off, read_window.col_off + read_window.width)
        latitude = dataset.transform.f + (rows + 0.5) * dataset.transform.e
        longitude = dataset.transform.c + (cols + 0.5) * dataset.transform.a
        lon_grid, lat_grid = np.meshgrid(longitude, latitude)
        spacing = abs(dataset.transform.a)
        east_m, north_m = ground_spacing_m(latitude, spacing, spacing)
        pixel_area = (east_m * north_m)[:, None]
        x_coord, y_coord = forward(lon_grid, lat_grid)
        cell_ix = np.floor(x_coord / CELL_M).astype(np.int32)
        cell_iy = np.floor(y_coord / CELL_M).astype(np.int32)
        in_range = (
            (cell_ix >= ix_min) & (cell_ix <= ix_max) & (cell_iy >= iy_min) & (cell_iy <= iy_max)
        )
        dense = np.full(values.shape, -1, dtype=np.int32)
        dense[in_range] = lookup[cell_iy[in_range] - iy_min, cell_ix[in_range] - ix_min]
        selected = dense >= 0
        selected[selected] = inside_mask(grid, lon_grid[selected], lat_grid[selected])
        if kind == "worldcover":
            flat_dense = dense[selected]
            flat_values = values[selected].astype(np.int32)
            flat_area = np.broadcast_to(pixel_area, values.shape)[selected]
            for code in (0, *CLASS_CODES):
                chosen = flat_values == code
                if np.any(chosen):
                    sums = np.bincount(flat_dense[chosen], weights=flat_area[chosen], minlength=count)
                    wc_area[:, code] += sums
            weight = flat_area
            np.add.at(analysis_x, flat_dense, x_coord[selected] * weight)
            np.add.at(analysis_y, flat_dense, y_coord[selected] * weight)
            np.add.at(analysis_w, flat_dense, weight)
        elif kind == "slope":
            flat_dense = dense[selected]
            flat_values = values[selected]
            flat_area = np.broadcast_to(pixel_area, values.shape)[selected]
            measured = flat_values != SLOPE_NODATA
            if np.any(~measured):
                slope_nodata_area[:] += np.bincount(flat_dense[~measured], weights=flat_area[~measured], minlength=count)
            if np.any(measured):
                use_dense = flat_dense[measured]
                use_values = flat_values[measured]
                use_area = flat_area[measured]
                slope_area[:] += np.bincount(use_dense, weights=use_area, minlength=count)
                slope_sum[:] += np.bincount(use_dense, weights=use_values * use_area, minlength=count)
                for slot, limit in enumerate((5.0, 10.0, 15.0)):
                    chosen = use_values < limit
                    if np.any(chosen):
                        slope_below[:, slot] += np.bincount(use_dense[chosen], weights=use_area[chosen], minlength=count)
                for index, value in zip(use_dense, use_values):
                    slope_values[int(index)].append(float(value))
        else:
            flat_dense = dense[selected]
            flat_values = values[selected]
            flat_area = np.broadcast_to(pixel_area, values.shape)[selected]
            measured = flat_values != ELEV_NODATA
            if np.any(measured):
                use_dense = flat_dense[measured]
                use_values = flat_values[measured].astype(np.float64)
                use_area = flat_area[measured]
                elev_area[:] += np.bincount(use_dense, weights=use_area, minlength=count)
                elev_sum[:] += np.bincount(use_dense, weights=use_values * use_area, minlength=count)
                for index, value in zip(use_dense, use_values):
                    elev_min[int(index)] = min(elev_min[int(index)], float(value))
                    elev_max[int(index)] = max(elev_max[int(index)], float(value))

    for window in WINDOWS:
        for path in sorted(WC_DIR.glob("*.tif")):
            with rasterio.open(path) as dataset:
                consume(dataset, "worldcover", window)
        with rasterio.open(SLOPE_PATH) as dataset:
            consume(dataset, "slope", window)
        with rasterio.open(ELEV_PATH) as dataset:
            consume(dataset, "elevation", window)

    records = {}
    for dense, key in enumerate(keys):
        records[key] = {
            "wc_area": wc_area[dense],
            "slope_area": float(slope_area[dense]),
            "slope_sum": float(slope_sum[dense]),
            "slope_below": slope_below[dense].copy(),
            "slope_nodata_area": float(slope_nodata_area[dense]),
            "slope_values": slope_values[dense],
            "elev_area": float(elev_area[dense]),
            "elev_sum": float(elev_sum[dense]),
            "elev_min": None if not math.isfinite(elev_min[dense]) else float(elev_min[dense]),
            "elev_max": None if not math.isfinite(elev_max[dense]) else float(elev_max[dense]),
            "analysis_x": float(analysis_x[dense]),
            "analysis_y": float(analysis_y[dense]),
            "analysis_w": float(analysis_w[dense]),
        }
    return records


def load_roads(window: dict) -> dict[str, list[tuple[float, float, float, float]]]:
    west = window["west"] - ROAD_MARGIN_DEG
    east = window["east"] + ROAD_MARGIN_DEG
    south = window["south"] - ROAD_MARGIN_DEG
    north = window["north"] + ROAD_MARGIN_DEG
    groups = {name: [] for name in ROAD_GROUPS}
    with ROADS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            feature = json.loads(line)
            coordinates = feature["geometry"]["coordinates"]
            longitudes = [point[0] for point in coordinates]
            latitudes = [point[1] for point in coordinates]
            if max(longitudes) < west or min(longitudes) > east or max(latitudes) < south or min(latitudes) > north:
                continue
            group = HIGHWAY_GROUP.get(feature["properties"]["highway"])
            if group is None:
                continue
            x_coord, y_coord = forward(longitudes, latitudes)
            for start, end in zip(zip(x_coord, y_coord), zip(x_coord[1:], y_coord[1:])):
                groups[group].append((float(start[0]), float(start[1]), float(end[0]), float(end[1])))
    return groups


def segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    if dx == 0.0 and dy == 0.0:
        return math.hypot(px - ax, py - ay)
    scale = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    scale = min(1.0, max(0.0, scale))
    return math.hypot(px - (ax + scale * dx), py - (ay + scale * dy))


def nearest_distance(px: float, py: float, segments: list[tuple[float, float, float, float]]) -> float | None:
    if not segments:
        return None
    best = min(segment_distance(px, py, *segment) for segment in segments)
    if best > SEARCH_RADIUS_M:
        return None
    return best


def blank(value, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def build_rows(cells, raster_stats, roads_by_window, solar) -> list[dict]:
    solar_by_id = {row["power_cell_id"]: row for row in solar}
    inventory_ids = set(solar_by_id)
    rows = []
    for (cell_ix, cell_iy), window_name in sorted(cells.items(), key=lambda item: (item[1], item[0][1], item[0][0])):
        stats = raster_stats[(cell_ix, cell_iy)]
        center_x = (cell_ix + 0.5) * CELL_M
        center_y = (cell_iy + 0.5) * CELL_M
        center_lon, center_lat = inverse(center_x, center_y)
        center_lon = float(center_lon)
        center_lat = float(center_lat)
        included = float(stats["wc_area"][list(CLASS_CODES)].sum() + stats["wc_area"][0])
        valid = float(stats["wc_area"][list(CLASS_CODES)].sum())
        if included <= 0.0:
            continue
        if stats["analysis_w"] > 0.0:
            analysis_x = stats["analysis_x"] / stats["analysis_w"]
            analysis_y = stats["analysis_y"] / stats["analysis_w"]
            analysis_lon, analysis_lat = inverse(analysis_x, analysis_y)
            analysis_lon = float(analysis_lon)
            analysis_lat = float(analysis_lat)
        else:
            analysis_x = center_x
            analysis_y = center_y
            analysis_lon, analysis_lat = center_lon, center_lat
        power_id, power_lat, power_lon = parent_power(analysis_lon, analysis_lat)
        solar_row = solar_by_id.get(power_id)
        fraction = included / 1_000_000.0 / 25.0
        slope_mean = stats["slope_sum"] / stats["slope_area"] if stats["slope_area"] else None
        slope_median = float(np.median(stats["slope_values"])) if stats["slope_values"] else None
        slope_total = stats["slope_area"] + stats["slope_nodata_area"]
        roads = roads_by_window[window_name]
        point_x = analysis_x if stats["analysis_w"] else center_x
        point_y = analysis_y if stats["analysis_w"] else center_y
        distances = {name: nearest_distance(point_x, point_y, roads[name]) for name in ROAD_GROUPS}
        finite = [value for value in distances.values() if value is not None]
        row = {
            "candidate_id": f"C5K_{cell_ix}_{cell_iy}",
            "pilot_window": window_name,
            "grid_ix": cell_ix,
            "grid_iy": cell_iy,
            "center_x_m": center_x,
            "center_y_m": center_y,
            "center_longitude": center_lon,
            "center_latitude": center_lat,
            "analysis_longitude": analysis_lon,
            "analysis_latitude": analysis_lat,
            "nominal_area_km2": 25.0,
            "included_area_km2": included / 1_000_000.0,
            "included_fraction": fraction,
            "boundary_cell": fraction < 0.98,
            "power_cell_id": power_id,
            "power_cell_latitude": power_lat,
            "power_cell_longitude": power_lon,
            "power_cell_in_inventory": power_id in inventory_ids,
            "solar_mean_complete_years": None if solar_row is None else solar_row["mean_complete_years"],
            "solar_complete_month_count": None if solar_row is None else solar_row["complete_year_observation_count"],
            "solar_units": "kW-hr/m^2/day",
            "elev_mean_m": None if stats["elev_area"] == 0 else stats["elev_sum"] / stats["elev_area"],
            "elev_min_m": stats["elev_min"],
            "elev_max_m": stats["elev_max"],
            "slope_mean_deg": slope_mean,
            "slope_median_deg": slope_median,
            "slope_post_count": len(stats["slope_values"]),
            "slope_nodata_fraction": None if slope_total == 0 else stats["slope_nodata_area"] / slope_total,
            "slope_proportion_below_5deg": None if stats["slope_area"] == 0 else stats["slope_below"][0] / stats["slope_area"],
            "slope_proportion_below_10deg": None if stats["slope_area"] == 0 else stats["slope_below"][1] / stats["slope_area"],
            "slope_proportion_below_15deg": None if stats["slope_area"] == 0 else stats["slope_below"][2] / stats["slope_area"],
            "lc_valid_area_km2": valid / 1_000_000.0,
            "lc_nodata_fraction": 0.0 if included == 0 else float(stats["wc_area"][0]) / included,
        }
        for code, field in CLASS_FIELDS.items():
            row[field] = None if valid == 0 else float(stats["wc_area"][code]) / valid
        for name, distance in distances.items():
            row[f"dist_{name}_m"] = distance
        row["dist_nearest_vehicle_m"] = min(finite) if finite else None
        row["road_search_radius_m"] = SEARCH_RADIUS_M
        row["road_search_complete"] = all(value is not None for value in distances.values())
        rows.append(row)
    return rows


def validate(rows: list[dict], roundtrip_m: float) -> dict:
    if roundtrip_m > 1.0:
        raise RuntimeError(f"Albers round trip error is {roundtrip_m:.3f} m.")
    if len(rows) < 8:
        raise RuntimeError(f"The pilot kept only {len(rows)} cells.")
    interior = [row for row in rows if row["pilot_window"] == "interior_power_edge" and not row["boundary_cell"]]
    if not interior:
        raise RuntimeError("The interior window produced no full cell.")
    for row in interior:
        if not 24.0 <= row["included_area_km2"] <= 26.0:
            raise RuntimeError(f"{row['candidate_id']} interior area is {row['included_area_km2']:.3f} km2.")
    coast = [row for row in rows if row["pilot_window"] == "karachi_coast"]
    partial = [row for row in coast if row["included_fraction"] < 0.98]
    if not partial:
        raise RuntimeError("The coastal window produced no partial cell.")
    parents = {row["power_cell_id"] for row in rows if row["pilot_window"] == "interior_power_edge"}
    if len(parents) < 2:
        raise RuntimeError("The interior window did not cross a POWER cell boundary.")
    solar_values: dict[str, float] = {}
    for row in rows:
        proportions = [row[field] for field in CLASS_FIELDS.values() if row[field] is not None]
        if proportions and abs(sum(proportions) - 1.0) > 0.001:
            raise RuntimeError(f"{row['candidate_id']} land-cover proportions sum to {sum(proportions):.4f}.")
        below = [
            row["slope_proportion_below_5deg"],
            row["slope_proportion_below_10deg"],
            row["slope_proportion_below_15deg"],
        ]
        if all(value is not None for value in below) and not (below[0] <= below[1] <= below[2] <= 1.0):
            raise RuntimeError(f"{row['candidate_id']} slope proportions are not ordered.")
        nearest = row["dist_nearest_vehicle_m"]
        for name in ROAD_GROUPS:
            distance = row[f"dist_{name}_m"]
            if nearest is not None and distance is not None and nearest > distance + 0.01:
                raise RuntimeError(f"{row['candidate_id']} nearest road exceeds a class distance.")
        if row["power_cell_in_inventory"]:
            seen = solar_values.setdefault(row["power_cell_id"], row["solar_mean_complete_years"])
            if seen != row["solar_mean_complete_years"]:
                raise RuntimeError("One POWER parent was assigned two solar means.")
        expected, _, _ = parent_power(row["analysis_longitude"], row["analysis_latitude"])
        if expected != row["power_cell_id"]:
            raise RuntimeError(f"{row['candidate_id']} parent id does not match the half-open rule.")
    return {
        "cells": len(rows),
        "interior_full_cells": len(interior),
        "coastal_cells": len(coast),
        "coastal_partial_cells": len(partial),
        "interior_power_parents": sorted(parents),
        "roundtrip_m": roundtrip_m,
    }


def write_csv(rows: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    temporary = CANDIDATE_PATH.with_suffix(".csv.partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            output = {}
            for key, value in row.items():
                if isinstance(value, float):
                    output[key] = f"{value:.6f}"
                elif isinstance(value, bool):
                    output[key] = "true" if value else "false"
                elif value is None:
                    output[key] = ""
                else:
                    output[key] = value
            writer.writerow(output)
    temporary.replace(CANDIDATE_PATH)


def main() -> None:
    started = time.perf_counter()
    _prepare_albers()
    before = source_sizes()
    sample_lon = np.linspace(61.0, 77.0, 9)
    sample_lat = np.linspace(24.0, 37.0, 9)
    lon_grid, lat_grid = np.meshgrid(sample_lon, sample_lat)
    back_lon, back_lat = inverse(*forward(lon_grid, lat_grid))
    east_m, north_m = ground_spacing_m(lat_grid, back_lon - lon_grid, back_lat - lat_grid)
    roundtrip_m = float(np.max(np.hypot(east_m, north_m)))
    polygons, _properties = __import__("collect_nasa_power_monthly", fromlist=["load_polygons"]).load_polygons(BOUNDARY_PATH)
    grid = BoundaryGrid(polygons)
    cells = select_cells()
    print(f"Candidate cells in the two windows: {len(cells)}", flush=True)
    raster_stats = accumulate_rasters(cells, grid)
    roads_by_window = {window["pilot_window"]: load_roads(window) for window in WINDOWS}
    print(
        {name: {group: len(segments) for group, segments in groups.items()} for name, groups in roads_by_window.items()},
        flush=True,
    )
    solar = location_statistics(load_monthly(MONTHLY_PATH), load_inventory(INVENTORY_PATH))
    rows = build_rows(cells, raster_stats, roads_by_window, solar)
    checks = validate(rows, roundtrip_m)
    write_csv(rows)
    if source_sizes() != before:
        raise RuntimeError("A source dataset changed size during the pilot.")
    elapsed = time.perf_counter() - started
    summary = {
        "elapsed_seconds": round(elapsed, 1),
        "proj": PROJ_STRING,
        "cell_m": CELL_M,
        "checks": checks,
        "windows": WINDOWS,
        "rows": len(rows),
        "included_area_km2_min": min(row["included_area_km2"] for row in rows),
        "included_area_km2_max": max(row["included_area_km2"] for row in rows),
        "power_cells": sorted({row["power_cell_id"] for row in rows}),
        "road_segments": {
            name: {group: len(segments) for group, segments in groups.items()}
            for name, groups in roads_by_window.items()
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Wrote {CANDIDATE_PATH.relative_to(ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    main()
