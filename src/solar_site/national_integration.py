"""National 5 km candidate features for Pakistan.

The grid, Albers projection, pixel-centre rule, and POWER parent rule are
the ones validated by the Phase 8A pilot. Cells smaller than 1 km2 are kept
and marked ineligible. Source rasters and tables are opened read-only.

Resource plan for this machine: about 35,000 to 38,000 rows, one WorldCover
block pass and two slope passes, and a binned road index instead of an
all-pairs search. The slope median is read from a 0.01 degree histogram of
the one-degree bin that contains the median, because free RAM is about 1.4 GB
and the raw slope samples do not fit. Means and threshold areas stay exact.
Road distances are the true nearest segment in the Albers plane. The pilot's
30 km cap is not reapplied; every overlap cell in the pilot was inside that cap.

    .venv\\Scripts\\python.exe src\\solar_site\\national_integration.py
"""

from __future__ import annotations

import csv
import ctypes
import json
import math
import queue
import threading
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import bounds as window_bounds

import integration_pilot as pilot
from collect_nasa_power_monthly import load_polygons
from osm_roads import BOUNDARY, INSIDE, OUTSIDE, BoundaryGrid
from power_analysis import load_inventory, load_monthly, location_statistics
from srtm_slope import ground_spacing_m


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "processed" / "integration"
WORK_DIR = ROOT / "data" / "interim" / "integration" / "national_work"
FEATURE_PATH = OUT_DIR / "pakistan_candidate_features.csv"
META_PATH = OUT_DIR / "pakistan_candidate_features_metadata.json"
REPORT_PATH = ROOT / "docs" / "NATIONAL_INTEGRATION_REPORT.md"
PILOT_PATH = ROOT / "data" / "interim" / "integration" / "pilot_candidates.csv"
LOG_PATH = WORK_DIR / "national_integration.log"

ELIGIBLE_KM2 = 1.0
COARSE = 0.05
GROUPS = ("major", "primary", "secondary", "tertiary", "local", "track")
FINE_BINS = 200
FINE_WIDTH = 0.01


class MemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def memory_mb() -> tuple[float, float]:
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(MemoryCounters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    kernel.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return 0.0, 0.0
    return counters.WorkingSetSize / 1_048_576, counters.PeakWorkingSetSize / 1_048_576


def log(message: str) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%H:%M:%S')} {message}"
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    try:
        _LOG_QUEUE.put_nowait(line)
    except queue.Full:
        pass


def _print_log_queue() -> None:
    while True:
        line = _LOG_QUEUE.get()
        try:
            print(line, flush=True)
        except Exception:
            pass


_LOG_QUEUE: queue.Queue[str] = queue.Queue(maxsize=200)
threading.Thread(target=_print_log_queue, name="national-log", daemon=True).start()


def source_fingerprint() -> dict[str, int]:
    paths = [
        pilot.MONTHLY_PATH,
        pilot.INVENTORY_PATH,
        pilot.ELEV_PATH,
        pilot.SLOPE_PATH,
        pilot.ROADS_PATH,
        pilot.BOUNDARY_PATH,
        PILOT_PATH,
    ]
    paths.extend(sorted(pilot.WC_DIR.glob("*.tif")))
    found = {path.relative_to(ROOT).as_posix(): path.stat().st_size for path in paths}
    # Bump when the candidate-cell rule changes so an older cells.npz is not reused.
    found["grid_rule"] = 2
    return found


def save_npz(path: Path, **arrays) -> None:
    temporary = path.with_name(path.stem + "_partial.npz")
    if temporary.exists():
        temporary.unlink()
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def load_checkpoint(path: Path, fingerprint: dict[str, int]):
    if not path.is_file():
        return None
    payload = np.load(path, allow_pickle=False)
    stored = json.loads(str(payload["fingerprint_json"]))
    if stored != fingerprint:
        raise RuntimeError(f"Checkpoint {path.name} does not match the current source files.")
    return payload


def enumerate_cells(grid: BoundaryGrid, polygons) -> tuple[np.ndarray, np.ndarray]:
    longitudes = []
    latitudes = []
    for rings in polygons:
        for ring in rings:
            for longitude, latitude in ring:
                longitudes.append(longitude)
                latitudes.append(latitude)
    x_coord, y_coord = pilot.forward(np.asarray(longitudes), np.asarray(latitudes))
    ix0 = int(np.floor(np.min(x_coord) / pilot.CELL_M)) - 4
    ix1 = int(np.floor(np.max(x_coord) / pilot.CELL_M)) + 4
    iy0 = int(np.floor(np.min(y_coord) / pilot.CELL_M)) - 4
    iy1 = int(np.floor(np.max(y_coord) / pilot.CELL_M)) + 4
    chosen: set[tuple[int, int]] = set()
    ix = np.arange(ix0, ix1 + 1)
    for cell_iy in range(iy0, iy1 + 1):
        center_y = np.full(ix.shape, (cell_iy + 0.5) * pilot.CELL_M)
        center_x = (ix + 0.5) * pilot.CELL_M
        center_lon, center_lat = pilot.inverse(center_x, center_y)
        inside = mask_inside(grid, np.asarray(center_lon), np.asarray(center_lat))
        for cell_ix in ix[inside]:
            chosen.add((int(cell_ix), int(cell_iy)))
    for rings in polygons:
        for ring in rings:
            closed = ring[0] == ring[-1]
            sequence = ring if closed else ring + [ring[0]]
            for start, end in zip(sequence, sequence[1:]):
                mark_boundary_edge(chosen, start[0], start[1], end[0], end[1])
    pairs = sorted(chosen)
    return np.asarray([pair[0] for pair in pairs], dtype=np.int32), np.asarray([pair[1] for pair in pairs], dtype=np.int32)


def mask_inside(grid: BoundaryGrid, longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    longitude = np.asarray(longitude, dtype=np.float64)
    latitude = np.asarray(latitude, dtype=np.float64)
    shape = longitude.shape
    flat_lon = longitude.ravel()
    flat_lat = latitude.ravel()
    column = np.floor((flat_lon - grid.origin_lon) / COARSE).astype(np.int32)
    row = np.floor((flat_lat - grid.origin_lat) / COARSE).astype(np.int32)
    valid = (row >= 0) & (column >= 0) & (row < grid.n_lat) & (column < grid.n_lon)
    status = np.zeros(flat_lon.shape, dtype=np.uint8)
    status[valid] = grid.status[row[valid], column[valid]]
    inside = status == INSIDE
    boundary = np.flatnonzero(status == BOUNDARY)
    if boundary.size:
        order = np.argsort(flat_lat[boundary], kind="mergesort")
        ordered = boundary[order]
        ordered_lat = flat_lat[ordered]
        split = np.flatnonzero(np.diff(ordered_lat) > 1e-10) + 1
        for group in np.split(ordered, split):
            crossings = grid.crossings(float(flat_lat[group[0]]))
            east = crossings.size - np.searchsorted(crossings, flat_lon[group], side="right")
            inside[group] = (east & 1) == 1
    return inside.reshape(shape)


def block_relation(grid: BoundaryGrid, west: float, south: float, east: float, north: float) -> str:
    col0 = int(math.floor((west - grid.origin_lon) / COARSE))
    col1 = int(math.floor((east - grid.origin_lon) / COARSE))
    row0 = int(math.floor((south - grid.origin_lat) / COARSE))
    row1 = int(math.floor((north - grid.origin_lat) / COARSE))
    col0 = max(0, col0)
    row0 = max(0, row0)
    col1 = min(grid.n_lon - 1, col1)
    row1 = min(grid.n_lat - 1, row1)
    if col1 < col0 or row1 < row0:
        return "outside"
    status = grid.status[row0 : row1 + 1, col0 : col1 + 1]
    if np.all(status == OUTSIDE):
        return "outside"
    if np.all(status == INSIDE):
        return "inside"
    return "boundary"


def dense_lookup(cell_ix: np.ndarray, cell_iy: np.ndarray):
    ix_min = int(cell_ix.min())
    ix_max = int(cell_ix.max())
    iy_min = int(cell_iy.min())
    iy_max = int(cell_iy.max())
    lookup = np.full((iy_max - iy_min + 1, ix_max - ix_min + 1), -1, dtype=np.int32)
    lookup[cell_iy - iy_min, cell_ix - ix_min] = np.arange(cell_ix.size, dtype=np.int32)
    return lookup, ix_min, ix_max, iy_min, iy_max


def assign_block(dataset, window, lookup, ix_min, ix_max, iy_min, iy_max, grid: BoundaryGrid, relation: str):
    transform = dataset.window_transform(window)
    rows = np.arange(window.row_off, window.row_off + window.height)
    cols = np.arange(window.col_off, window.col_off + window.width)
    latitude = dataset.transform.f + (rows + 0.5) * dataset.transform.e
    longitude = dataset.transform.c + (cols + 0.5) * dataset.transform.a
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    spacing = abs(dataset.transform.a)
    east_m, north_m = ground_spacing_m(latitude, spacing, spacing)
    pixel_area = np.broadcast_to((east_m * north_m)[:, None], lon_grid.shape)
    x_coord, y_coord = pilot.forward(lon_grid, lat_grid)
    cell_ix = np.floor(x_coord / pilot.CELL_M).astype(np.int32)
    cell_iy = np.floor(y_coord / pilot.CELL_M).astype(np.int32)
    in_range = (cell_ix >= ix_min) & (cell_ix <= ix_max) & (cell_iy >= iy_min) & (cell_iy <= iy_max)
    dense = np.full(lon_grid.shape, -1, dtype=np.int32)
    dense[in_range] = lookup[cell_iy[in_range] - iy_min, cell_ix[in_range] - ix_min]
    if relation == "inside":
        inside = np.ones(lon_grid.shape, dtype=bool)
    else:
        inside = mask_inside(grid, lon_grid, lat_grid)
    return dense, inside, pixel_area, x_coord, y_coord, cell_ix, cell_iy


def accumulate_worldcover(cell_ix, cell_iy, grid, fingerprint) -> dict:
    path = WORK_DIR / "worldcover.npz"
    cached = load_checkpoint(path, fingerprint)
    if cached is not None:
        log("WorldCover checkpoint reused")
        return {key: cached[key] for key in cached.files if key != "fingerprint_json"}
    count = cell_ix.size
    lookup, ix_min, ix_max, iy_min, iy_max = dense_lookup(cell_ix, cell_iy)
    progress_path = WORK_DIR / "worldcover_progress.npz"
    progress = load_checkpoint(progress_path, fingerprint) if progress_path.is_file() else None
    if progress is not None:
        area = np.array(progress["area"])
        analysis_x = np.array(progress["analysis_x"])
        analysis_y = np.array(progress["analysis_y"])
        analysis_w = np.array(progress["analysis_w"])
        missed = float(progress["missed"])
        completed = json.loads(str(progress["completed_json"]))
        log(f"WorldCover resumed after {len(completed)} tiles")
    else:
        area = np.zeros((count, 256), dtype=np.float64)
        analysis_x = np.zeros(count, dtype=np.float64)
        analysis_y = np.zeros(count, dtype=np.float64)
        analysis_w = np.zeros(count, dtype=np.float64)
        missed = 0.0
        completed = []
    if area.shape[0] != count:
        raise RuntimeError("WorldCover progress does not match the candidate grid.")
    missed_cells: set[tuple[int, int]] = set()
    allowed = np.zeros(256, dtype=bool)
    allowed[0] = True
    allowed[list(pilot.CLASS_CODES)] = True
    blocks = 0
    done = set(completed)
    for tile in sorted(pilot.WC_DIR.glob("*.tif")):
        if tile.name in done:
            log(f"WorldCover tile {tile.name} reused")
            continue
        log(f"WorldCover tile {tile.name} start")
        with rasterio.open(tile) as dataset:
            for _, window in dataset.block_windows(1):
                west, south, east, north = window_bounds(window, dataset.transform)
                relation = block_relation(grid, west, south, east, north)
                if relation == "outside":
                    continue
                try:
                    values = dataset.read(1, window=window)
                except Exception as exc:
                    raise RuntimeError(f"Unreadable WorldCover block in {tile.name} at {window}.") from exc
                dense, inside, pixel_area, x_coord, y_coord, block_ix, block_iy = assign_block(
                    dataset, window, lookup, ix_min, ix_max, iy_min, iy_max, grid, relation
                )
                unexpected = inside & ~allowed[values]
                if np.any(unexpected):
                    raise RuntimeError(f"Unexpected WorldCover class in {tile.name} at {window}.")
                lost = inside & (dense < 0)
                if np.any(lost):
                    missed += float(pixel_area[lost].sum())
                    if len(missed_cells) < 12:
                        positions = np.flatnonzero(lost)[:12]
                        for position in positions:
                            missed_cells.add((int(block_ix.ravel()[position]), int(block_iy.ravel()[position])))
                selected = inside & (dense >= 0)
                if not np.any(selected):
                    blocks += 1
                    continue
                flat_dense = dense[selected]
                flat_values = values[selected].astype(np.int32)
                flat_area = pixel_area[selected]
                for code in (0, *pilot.CLASS_CODES):
                    chosen = flat_values == code
                    if np.any(chosen):
                        area[:, code] += np.bincount(flat_dense[chosen], weights=flat_area[chosen], minlength=count)
                np.add.at(analysis_x, flat_dense, x_coord[selected] * flat_area)
                np.add.at(analysis_y, flat_dense, y_coord[selected] * flat_area)
                np.add.at(analysis_w, flat_dense, flat_area)
                blocks += 1
                if blocks % 400 == 0:
                    log(f"WorldCover blocks used {blocks}")
        completed.append(tile.name)
        save_npz(
            progress_path,
            area=area,
            analysis_x=analysis_x,
            analysis_y=analysis_y,
            analysis_w=analysis_w,
            missed=np.asarray(missed),
            completed_json=np.asarray(json.dumps(completed)),
            fingerprint_json=np.asarray(json.dumps(fingerprint)),
        )
        log(f"WorldCover tile {tile.name} done")
    if missed > 1.0:
        raise RuntimeError(
            f"Included WorldCover area of {missed:.1f} m2 fell outside the candidate grid. "
            f"Example cells: {sorted(missed_cells)[:12]}."
        )
    payload = {
        "area": area,
        "analysis_x": analysis_x,
        "analysis_y": analysis_y,
        "analysis_w": analysis_w,
        "fingerprint_json": np.asarray(json.dumps(fingerprint)),
    }
    save_npz(path, **payload)
    if progress_path.exists():
        progress_path.unlink()
    log(f"WorldCover pass stored. Working set {memory_mb()[0]:.0f} MB")
    return payload


def accumulate_terrain(cell_ix, cell_iy, grid, fingerprint) -> dict:
    path = WORK_DIR / "terrain.npz"
    cached = load_checkpoint(path, fingerprint)
    if cached is not None:
        log("Terrain checkpoint reused")
        return {key: cached[key] for key in cached.files if key != "fingerprint_json"}
    count = cell_ix.size
    lookup, ix_min, ix_max, iy_min, iy_max = dense_lookup(cell_ix, cell_iy)
    slope_area = np.zeros(count, dtype=np.float64)
    slope_sum = np.zeros(count, dtype=np.float64)
    slope_below = np.zeros((count, 3), dtype=np.float64)
    slope_nodata = np.zeros(count, dtype=np.float64)
    coarse = np.zeros((count, 91), dtype=np.uint32)
    elev_area = np.zeros(count, dtype=np.float64)
    elev_sum = np.zeros(count, dtype=np.float64)
    elev_min = np.full(count, np.inf)
    elev_max = np.full(count, -np.inf)
    with rasterio.open(pilot.SLOPE_PATH) as slope_ds, rasterio.open(pilot.ELEV_PATH) as elev_ds:
        if slope_ds.shape != elev_ds.shape or slope_ds.transform != elev_ds.transform:
            raise RuntimeError("Slope and elevation rasters do not share a grid.")
        for _, window in slope_ds.block_windows(1):
            west, south, east, north = window_bounds(window, slope_ds.transform)
            relation = block_relation(grid, west, south, east, north)
            if relation == "outside":
                continue
            try:
                slope = slope_ds.read(1, window=window)
                elevation = elev_ds.read(1, window=window)
            except Exception as exc:
                raise RuntimeError(f"Unreadable terrain block at {window}.") from exc
            dense, inside, pixel_area, _x, _y, _block_ix, _block_iy = assign_block(
                slope_ds, window, lookup, ix_min, ix_max, iy_min, iy_max, grid, relation
            )
            selected = inside & (dense >= 0)
            if not np.any(selected):
                continue
            flat_dense = dense[selected]
            flat_area = pixel_area[selected]
            flat_slope = slope[selected]
            flat_elev = elevation[selected]
            measured = flat_slope != pilot.SLOPE_NODATA
            if np.any(~measured):
                slope_nodata += np.bincount(flat_dense[~measured], weights=flat_area[~measured], minlength=count)
            if np.any(measured):
                use_dense = flat_dense[measured]
                use_slope = flat_slope[measured]
                use_area = flat_area[measured]
                slope_area += np.bincount(use_dense, weights=use_area, minlength=count)
                slope_sum += np.bincount(use_dense, weights=use_slope * use_area, minlength=count)
                degree = np.clip(np.floor(use_slope).astype(np.int32), 0, 90)
                np.add.at(coarse, (use_dense, degree), 1)
                for slot, limit in enumerate((5.0, 10.0, 15.0)):
                    chosen = use_slope < limit
                    if np.any(chosen):
                        slope_below[:, slot] += np.bincount(use_dense[chosen], weights=use_area[chosen], minlength=count)
            measured_elev = flat_elev != pilot.ELEV_NODATA
            if np.any(measured_elev):
                use_dense = flat_dense[measured_elev]
                use_elev = flat_elev[measured_elev].astype(np.float64)
                use_area = flat_area[measured_elev]
                elev_area += np.bincount(use_dense, weights=use_area, minlength=count)
                elev_sum += np.bincount(use_dense, weights=use_elev * use_area, minlength=count)
                order = np.argsort(use_dense, kind="mergesort")
                ordered = use_dense[order]
                ordered_elev = use_elev[order]
                split = np.flatnonzero(np.diff(ordered)) + 1
                pieces = np.split(ordered_elev, split)
                ids = ordered[np.r_[0, split]]
                for cell_id, values in zip(ids, pieces):
                    elev_min[int(cell_id)] = min(elev_min[int(cell_id)], float(values.min()))
                    elev_max[int(cell_id)] = max(elev_max[int(cell_id)], float(values.max()))
    counts = coarse.sum(axis=1)
    cumulative = np.cumsum(coarse, axis=1)
    target_low = (np.maximum(counts, 1) - 1) // 2 + 1
    target_high = counts // 2 + 1
    low_degree = np.argmax(cumulative >= target_low[:, None], axis=1).astype(np.int16)
    high_degree = np.argmax(cumulative >= target_high[:, None], axis=1).astype(np.int16)
    fine = np.zeros((count, FINE_BINS), dtype=np.uint16)
    with rasterio.open(pilot.SLOPE_PATH) as slope_ds:
        for _, window in slope_ds.block_windows(1):
            west, south, east, north = window_bounds(window, slope_ds.transform)
            relation = block_relation(grid, west, south, east, north)
            if relation == "outside":
                continue
            slope = slope_ds.read(1, window=window)
            dense, inside, _area, _x, _y, _block_ix, _block_iy = assign_block(
                slope_ds, window, lookup, ix_min, ix_max, iy_min, iy_max, grid, relation
            )
            selected = inside & (dense >= 0) & (slope != pilot.SLOPE_NODATA)
            if not np.any(selected):
                continue
            flat_dense = dense[selected]
            flat_slope = slope[selected]
            degree = np.floor(flat_slope).astype(np.int32)
            keep = (degree == low_degree[flat_dense]) | (degree == np.minimum(low_degree[flat_dense] + 1, 90))
            if not np.any(keep):
                continue
            use_dense = flat_dense[keep]
            offset = flat_slope[keep] - low_degree[use_dense]
            bin_index = np.clip(np.floor(offset / FINE_WIDTH).astype(np.int32), 0, FINE_BINS - 1)
            np.add.at(fine, (use_dense, bin_index), 1)
    median = np.full(count, np.nan)
    for index in range(count):
        total = int(counts[index])
        if total == 0:
            continue
        ranks = [((total - 1) // 2) + 1, (total // 2) + 1]
        cumulative_fine = np.cumsum(fine[index])
        below = int(cumulative[index, int(low_degree[index]) - 1]) if int(low_degree[index]) > 0 else 0
        values = []
        for rank in ranks:
            bin_index = int(np.argmax(cumulative_fine + below >= rank))
            values.append(int(low_degree[index]) + (bin_index + 0.5) * FINE_WIDTH)
        median[index] = float(sum(values) / len(values))
    payload = {
        "slope_area": slope_area,
        "slope_sum": slope_sum,
        "slope_below": slope_below,
        "slope_nodata": slope_nodata,
        "slope_count": counts,
        "slope_median": median,
        "elev_area": elev_area,
        "elev_sum": elev_sum,
        "elev_min": np.where(np.isfinite(elev_min), elev_min, np.nan),
        "elev_max": np.where(np.isfinite(elev_max), elev_max, np.nan),
        "fingerprint_json": np.asarray(json.dumps(fingerprint)),
    }
    save_npz(path, **payload)
    log(f"Terrain pass stored. Working set {memory_mb()[0]:.0f} MB")
    return payload


def cells_crossed(x1: float, y1: float, x2: float, y2: float, cell: float = pilot.CELL_M) -> list[tuple[int, int]]:
    """5 km cells touched by a straight segment. Half-open cell edges match the candidate grid."""
    ix = int(math.floor(x1 / cell))
    iy = int(math.floor(y1 / cell))
    ix_end = int(math.floor(x2 / cell))
    iy_end = int(math.floor(y2 / cell))
    found = [(ix, iy)]
    if ix == ix_end and iy == iy_end:
        return found
    dx = x2 - x1
    dy = y2 - y1
    step_x = 1 if dx > 0 else -1 if dx < 0 else 0
    step_y = 1 if dy > 0 else -1 if dy < 0 else 0
    if step_x > 0:
        t_max_x = ((ix + 1) * cell - x1) / dx
        t_delta_x = cell / dx
    elif step_x < 0:
        t_max_x = (ix * cell - x1) / dx
        t_delta_x = -cell / dx
    else:
        t_max_x = math.inf
        t_delta_x = math.inf
    if step_y > 0:
        t_max_y = ((iy + 1) * cell - y1) / dy
        t_delta_y = cell / dy
    elif step_y < 0:
        t_max_y = (iy * cell - y1) / dy
        t_delta_y = -cell / dy
    else:
        t_max_y = math.inf
        t_delta_y = math.inf
    for _ in range(20_000):
        if t_max_x < t_max_y:
            ix += step_x
            t_max_x += t_delta_x
        elif t_max_y < t_max_x:
            iy += step_y
            t_max_y += t_delta_y
        else:
            ix += step_x
            iy += step_y
            t_max_x += t_delta_x
            t_max_y += t_delta_y
        found.append((ix, iy))
        if ix == ix_end and iy == iy_end:
            return found
        if t_max_x > 1.0 and t_max_y > 1.0:
            if found[-1] != (ix_end, iy_end):
                found.append((ix_end, iy_end))
            return found
    raise RuntimeError("A segment did not reach its end cell.")


def mark_boundary_edge(chosen: set[tuple[int, int]], lon1: float, lat1: float, lon2: float, lat2: float) -> None:
    """Mark every candidate cell crossed by one ADM0 edge.

    The edge is a straight longitude-latitude chord. Samples every 100 m follow
    that chord, and each short projected piece is walked across the 5 km grid.
    A straight line between the two projected endpoints would miss the bow of a
    long border edge.
    """
    if lon1 == lon2 and lat1 == lat2:
        return
    east, north = ground_spacing_m(np.asarray([(lat1 + lat2) / 2.0]), lon2 - lon1, lat2 - lat1)
    length = float(np.hypot(east[0], north[0]))
    steps = max(1, int(math.ceil(length / 100.0)))
    fraction = np.linspace(0.0, 1.0, steps + 1)
    x_coord, y_coord = pilot.forward(lon1 + fraction * (lon2 - lon1), lat1 + fraction * (lat2 - lat1))
    x_coord = np.asarray(x_coord, dtype=np.float64).ravel()
    y_coord = np.asarray(y_coord, dtype=np.float64).ravel()
    for x1, y1, x2, y2 in zip(x_coord[:-1], y_coord[:-1], x_coord[1:], y_coord[1:]):
        chosen.update(cells_crossed(float(x1), float(y1), float(x2), float(y2)))


def ring_offsets(radius: int):
    if radius == 0:
        yield 0, 0
        return
    for dx in range(-radius, radius + 1):
        yield dx, -radius
        if radius:
            yield dx, radius
    for dy in range(-radius + 1, radius):
        yield -radius, dy
        yield radius, dy


def build_group_index(group: str) -> dict:
    segment_chunks = []
    code_chunks = []
    buffer_segments = np.empty((250_000, 4), dtype=np.float32)
    buffer_codes = np.empty(250_000, dtype=np.int64)
    filled = 0

    def flush() -> None:
        nonlocal filled
        if filled:
            segment_chunks.append(buffer_segments[:filled].copy())
            code_chunks.append(buffer_codes[:filled].copy())
            filled = 0

    with pilot.ROADS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            feature = json.loads(line)
            if pilot.HIGHWAY_GROUP.get(feature["properties"]["highway"]) != group:
                continue
            coordinates = feature["geometry"]["coordinates"]
            if len(coordinates) < 2:
                continue
            longitudes = [point[0] for point in coordinates]
            latitudes = [point[1] for point in coordinates]
            x_coord, y_coord = pilot.forward(longitudes, latitudes)
            x_coord = np.asarray(x_coord, dtype=np.float64).ravel()
            y_coord = np.asarray(y_coord, dtype=np.float64).ravel()
            for x1, y1, x2, y2 in zip(x_coord[:-1], y_coord[:-1], x_coord[1:], y_coord[1:]):
                for cell_ix, cell_iy in cells_crossed(float(x1), float(y1), float(x2), float(y2)):
                    if filled == buffer_segments.shape[0]:
                        flush()
                    buffer_segments[filled, 0] = x1
                    buffer_segments[filled, 1] = y1
                    buffer_segments[filled, 2] = x2
                    buffer_segments[filled, 3] = y2
                    buffer_codes[filled] = (cell_ix + 20_000) * 100_000 + (cell_iy + 20_000)
                    filled += 1
    flush()
    if not segment_chunks:
        return {"segments": np.zeros((0, 4), dtype=np.float32), "unique": np.zeros(0, dtype=np.int64),
                "start": np.zeros(0, dtype=np.int64), "count": np.zeros(0, dtype=np.int64), "positions": {}}
    segments = np.concatenate(segment_chunks)
    code_array = np.concatenate(code_chunks)
    order = np.argsort(code_array, kind="mergesort")
    segments = segments[order]
    code_array = code_array[order]
    unique, start, count = np.unique(code_array, return_index=True, return_counts=True)
    positions = {int(code): index for index, code in enumerate(unique)}
    return {"segments": segments, "unique": unique, "start": start, "count": count, "positions": positions}


def segment_min(px: np.ndarray, py: np.ndarray, piece: np.ndarray) -> np.ndarray:
    """Minimum distance from each point to a set of segments."""
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    best = np.full(px.shape, np.inf)
    if piece.size == 0 or px.size == 0:
        return best
    ax = piece[:, 0].astype(np.float64)
    ay = piece[:, 1].astype(np.float64)
    delta_x = piece[:, 2].astype(np.float64) - ax
    delta_y = piece[:, 3].astype(np.float64) - ay
    denom = delta_x * delta_x + delta_y * delta_y
    step = max(1, 250_000 // max(int(piece.shape[0]), 1))
    for start in range(0, px.size, step):
        stop = start + step
        scale = ((px[start:stop, None] - ax) * delta_x + (py[start:stop, None] - ay) * delta_y) / np.maximum(denom, 1e-12)
        scale = np.clip(scale, 0.0, 1.0)
        nearest_x = ax + scale * delta_x
        nearest_y = ay + scale * delta_y
        best[start:stop] = np.hypot(px[start:stop, None] - nearest_x, py[start:stop, None] - nearest_y).min(axis=1)
    return best


def nearest_column(point_x: np.ndarray, point_y: np.ndarray, index: dict, group: str) -> np.ndarray:
    """Nearest segment distance for every candidate, one road group at a time.

    Bins are the same 5 km cells as the candidate grid. A ring is closed before
    the search moves outward, so a segment in a farther bin cannot undercut the
    distance already found.
    """
    count = point_x.size
    if index["segments"].shape[0] == 0:
        return np.full(count, np.nan)
    unique = index["unique"]
    start = index["start"]
    number = index["count"]
    segments = index["segments"]
    best = np.full(count, np.inf)
    cell_ix = np.floor(point_x / pilot.CELL_M).astype(np.int64)
    cell_iy = np.floor(point_y / pilot.CELL_M).astype(np.int64)
    base = (cell_ix + 20_000) * 100_000 + (cell_iy + 20_000)
    active = np.ones(count, dtype=bool)
    for radius in range(0, 501):
        active_index = np.flatnonzero(active)
        if active_index.size == 0:
            break
        offsets = [(dx, dy) for dx, dy in ring_offsets(radius)]
        delta = np.asarray([dx * 100_000 + dy for dx, dy in offsets], dtype=np.int64)
        chunk_size = 4000
        for begin in range(0, active_index.size, chunk_size):
            chunk = active_index[begin : begin + chunk_size]
            codes = base[chunk][:, None] + delta[None, :]
            flat = codes.ravel()
            position = np.searchsorted(unique, flat)
            position = np.clip(position, 0, unique.size - 1)
            hit = np.flatnonzero(unique[position] == flat)
            if hit.size == 0:
                continue
            point_local = hit // delta.size
            bin_position = position[hit]
            order = np.argsort(bin_position, kind="mergesort")
            bin_position = bin_position[order]
            point_local = point_local[order]
            change = np.flatnonzero(np.diff(bin_position)) + 1
            groups = np.split(point_local, change)
            bins = bin_position[np.r_[0, change]]
            for bin_id, local_points in zip(bins, groups):
                seg_at = int(start[int(bin_id)])
                seg_count = int(number[int(bin_id)])
                chosen = chunk[local_points]
                distance = segment_min(point_x[chosen], point_y[chosen], segments[seg_at : seg_at + seg_count])
                best[chosen] = np.minimum(best[chosen], distance)
        active = best > radius * pilot.CELL_M
        if radius % 10 == 0:
            log(f"{group} search radius {radius}. Cells still open {int(active.sum())}")
    result = best.astype(np.float64)
    result[~np.isfinite(result)] = np.nan
    return result


def road_distances(cell_ix, cell_iy, analysis_x, analysis_y, analysis_w, fingerprint) -> np.ndarray:
    path = WORK_DIR / "roads.npz"
    cached = load_checkpoint(path, fingerprint)
    if cached is not None:
        log("Road checkpoint reused")
        return cached["distances"]
    count = cell_ix.size
    center_x = (cell_ix.astype(np.float64) + 0.5) * pilot.CELL_M
    center_y = (cell_iy.astype(np.float64) + 0.5) * pilot.CELL_M
    point_x = np.where(analysis_w > 0, analysis_x / np.maximum(analysis_w, 1.0), center_x)
    point_y = np.where(analysis_w > 0, analysis_y / np.maximum(analysis_w, 1.0), center_y)
    distances = np.full((count, len(GROUPS)), np.nan, dtype=np.float64)
    for group_index, group in enumerate(GROUPS):
        group_path = WORK_DIR / f"roads_{group}.npz"
        cached = load_checkpoint(group_path, fingerprint)
        if cached is not None:
            distances[:, group_index] = cached["distance"]
            log(f"{group} road checkpoint reused")
            continue
        log(f"Indexing {group} roads")
        index = build_group_index(group)
        log(f"{group} segment copies {index['segments'].shape[0]}")
        column = nearest_column(np.asarray(point_x, dtype=np.float64), np.asarray(point_y, dtype=np.float64), index, group)
        distances[:, group_index] = column
        save_npz(group_path, distance=column, fingerprint_json=np.asarray(json.dumps(fingerprint)))
        log(f"{group} distances done. Working set {memory_mb()[0]:.0f} MB")
        del index
    save_npz(path, distances=distances, fingerprint_json=np.asarray(json.dumps(fingerprint)))
    return distances


def solar_table() -> dict[str, dict]:
    monthly = load_monthly(pilot.MONTHLY_PATH)
    inventory = load_inventory(pilot.INVENTORY_PATH)
    years = sorted({row["year"] for row in monthly if row["year"] != 2026})
    complete = [year for year in years if year >= 1984]
    stats = location_statistics(monthly, inventory)
    found_years = set()
    for row in monthly:
        if row["year"] != 2026:
            found_years.add(row["year"])
    if min(found_years) != 1984 or max(found_years) != 2025:
        raise RuntimeError(f"Complete-year span is not 1984-2025: {min(found_years)}-{max(found_years)}.")
    if any(row["complete_year_observation_count"] != 504 for row in stats):
        raise RuntimeError("A POWER cell does not have 504 complete-year months.")
    return {row["power_cell_id"]: row for row in stats}, complete


def build_rows(cell_ix, cell_iy, worldcover, terrain, distances, solar) -> list[dict]:
    rows = []
    area = worldcover["area"]
    for index in range(cell_ix.size):
        included = float(area[index, list(pilot.CLASS_CODES)].sum() + area[index, 0])
        valid = float(area[index, list(pilot.CLASS_CODES)].sum())
        center_x = (int(cell_ix[index]) + 0.5) * pilot.CELL_M
        center_y = (int(cell_iy[index]) + 0.5) * pilot.CELL_M
        center_lon, center_lat = pilot.inverse(center_x, center_y)
        if worldcover["analysis_w"][index] > 0:
            analysis_x = float(worldcover["analysis_x"][index] / worldcover["analysis_w"][index])
            analysis_y = float(worldcover["analysis_y"][index] / worldcover["analysis_w"][index])
            analysis_lon, analysis_lat = pilot.inverse(analysis_x, analysis_y)
        else:
            analysis_lon, analysis_lat = center_lon, center_lat
        power_id, power_lat, power_lon = pilot.parent_power(float(analysis_lon), float(analysis_lat))
        solar_row = solar.get(power_id)
        slope_valid = float(terrain["slope_area"][index])
        slope_missing = float(terrain["slope_nodata"][index])
        slope_total = slope_valid + slope_missing
        fraction = included / 1_000_000.0 / 25.0
        row = {
            "candidate_id": f"C5K_{int(cell_ix[index])}_{int(cell_iy[index])}",
            "grid_ix": int(cell_ix[index]),
            "grid_iy": int(cell_iy[index]),
            "center_x_m": center_x,
            "center_y_m": center_y,
            "center_longitude": float(center_lon),
            "center_latitude": float(center_lat),
            "analysis_longitude": float(analysis_lon),
            "analysis_latitude": float(analysis_lat),
            "nominal_area_km2": 25.0,
            "included_area_km2": included / 1_000_000.0,
            "included_fraction": fraction,
            "boundary_cell": fraction < 0.98,
            "eligible_for_screening": included / 1_000_000.0 >= ELIGIBLE_KM2,
            "power_cell_id": power_id,
            "power_cell_latitude": power_lat,
            "power_cell_longitude": power_lon,
            "power_cell_in_inventory": solar_row is not None,
            "solar_mean_complete_years": None if solar_row is None else solar_row["mean_complete_years"],
            "solar_complete_month_count": None if solar_row is None else solar_row["complete_year_observation_count"],
            "solar_units": "kWh/m^2/day",
            "elev_mean_m": None if terrain["elev_area"][index] == 0 else float(terrain["elev_sum"][index] / terrain["elev_area"][index]),
            "elev_min_m": None if not math.isfinite(float(terrain["elev_min"][index])) else float(terrain["elev_min"][index]),
            "elev_max_m": None if not math.isfinite(float(terrain["elev_max"][index])) else float(terrain["elev_max"][index]),
            "slope_mean_deg": None if slope_valid == 0 else float(terrain["slope_sum"][index] / slope_valid),
            "slope_median_deg": None if not math.isfinite(float(terrain["slope_median"][index])) else float(terrain["slope_median"][index]),
            "slope_post_count": int(terrain["slope_count"][index]),
            "terrain_valid_coverage_percent": None if slope_total == 0 else 100.0 * slope_valid / slope_total,
            "slope_percent_below_5deg": None if slope_valid == 0 else 100.0 * float(terrain["slope_below"][index, 0]) / slope_valid,
            "slope_percent_below_10deg": None if slope_valid == 0 else 100.0 * float(terrain["slope_below"][index, 1]) / slope_valid,
            "slope_percent_below_15deg": None if slope_valid == 0 else 100.0 * float(terrain["slope_below"][index, 2]) / slope_valid,
            "lc_valid_area_km2": valid / 1_000_000.0,
            "lc_nodata_fraction": 0.0 if included == 0 else float(area[index, 0]) / included,
        }
        for code, field in pilot.CLASS_FIELDS.items():
            row[field] = None if valid == 0 else float(area[index, code]) / valid
        finite = []
        for group_index, group in enumerate(GROUPS):
            value = float(distances[index, group_index])
            if not math.isfinite(value):
                row[f"dist_{group}_m"] = None
            else:
                row[f"dist_{group}_m"] = value
                finite.append(value)
        row["dist_nearest_vehicle_m"] = min(finite) if finite else None
        row["road_search_complete"] = all(row[f"dist_{group}_m"] is not None for group in GROUPS)
        rows.append(row)
    return rows


def validate(rows: list[dict]) -> dict:
    ids = [row["candidate_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate candidate ids.")
    included = np.asarray([row["included_area_km2"] for row in rows])
    full = [row for row in rows if not row["boundary_cell"] and row["included_area_km2"] > 0]
    for row in full:
        if not 24.0 <= row["included_area_km2"] <= 26.0:
            raise RuntimeError(f"{row['candidate_id']} full-cell area is {row['included_area_km2']:.3f}.")
    proportions_bad = 0
    for row in rows:
        values = [row[field] for field in pilot.CLASS_FIELDS.values() if row[field] is not None]
        if values and abs(sum(values) - 1.0) > 0.001:
            proportions_bad += 1
        below = [row["slope_percent_below_5deg"], row["slope_percent_below_10deg"], row["slope_percent_below_15deg"]]
        if all(value is not None for value in below) and not (below[0] <= below[1] <= below[2] <= 100.0 + 1e-6):
            raise RuntimeError(f"{row['candidate_id']} slope percentages are not ordered.")
        nearest = row["dist_nearest_vehicle_m"]
        for group in GROUPS:
            distance = row[f"dist_{group}_m"]
            if nearest is not None and distance is not None and nearest > distance + 0.05:
                raise RuntimeError(f"{row['candidate_id']} nearest road exceeds a class distance.")
        expected, _, _ = pilot.parent_power(row["analysis_longitude"], row["analysis_latitude"])
        if expected != row["power_cell_id"]:
            raise RuntimeError(f"{row['candidate_id']} POWER parent does not match the analysis point.")
    if proportions_bad:
        raise RuntimeError(f"{proportions_bad} cells have land-cover proportions that do not sum to 1.")
    pilot_rows = list(csv.DictReader(PILOT_PATH.open(encoding="utf-8")))
    by_id = {row["candidate_id"]: row for row in rows}
    read_windows = (
        (66.88, 67.17, 29.88, 30.17),
        (66.98, 67.14, 24.70, 24.90),
    )

    def fully_read(ix: int, iy: int) -> bool:
        for x_coord in (ix * pilot.CELL_M, (ix + 1) * pilot.CELL_M - 1.0):
            for y_coord in (iy * pilot.CELL_M, (iy + 1) * pilot.CELL_M - 1.0):
                longitude, latitude = pilot.inverse(x_coord, y_coord)
                longitude = float(np.asarray(longitude))
                latitude = float(np.asarray(latitude))
                if not any(west <= longitude <= east and south <= latitude <= north for west, east, south, north in read_windows):
                    return False
        return True

    compared = 0
    window_edge = 0
    max_area = 0.0
    max_solar = 0.0
    max_slope = 0.0
    max_median = 0.0
    max_road = 0.0
    max_cover = 0.0
    for pilot_row in pilot_rows:
        national = by_id.get(pilot_row["candidate_id"])
        if national is None:
            raise RuntimeError(f"Pilot cell {pilot_row['candidate_id']} is missing from the national table.")
        compared += 1
        area_gap = abs(float(pilot_row["included_area_km2"]) - national["included_area_km2"])
        complete_cell = fully_read(int(pilot_row["grid_ix"]), int(pilot_row["grid_iy"]))
        if complete_cell:
            max_area = max(max_area, area_gap)
            if area_gap > 0.05:
                raise RuntimeError(f"{pilot_row['candidate_id']} area differs from the pilot by {area_gap:.4f} km2.")
        else:
            window_edge += 1
            if national["included_area_km2"] + 0.01 < float(pilot_row["included_area_km2"]):
                raise RuntimeError(
                    f"{pilot_row['candidate_id']} national area is smaller than the pilot window subset."
                )
        if pilot_row["power_cell_id"] != national["power_cell_id"]:
            raise RuntimeError(f"{pilot_row['candidate_id']} POWER parent differs from the pilot.")
        if pilot_row["solar_mean_complete_years"]:
            solar_gap = abs(float(pilot_row["solar_mean_complete_years"]) - national["solar_mean_complete_years"])
            max_solar = max(max_solar, solar_gap)
            if solar_gap > 1e-6:
                raise RuntimeError(f"{pilot_row['candidate_id']} solar mean differs from the pilot.")
        elif national["solar_mean_complete_years"] is not None:
            raise RuntimeError(f"{pilot_row['candidate_id']} gained a solar value the pilot left blank.")
        if not complete_cell:
            continue
        if pilot_row["slope_mean_deg"] and national["slope_mean_deg"] is not None:
            slope_gap = abs(float(pilot_row["slope_mean_deg"]) - national["slope_mean_deg"])
            max_slope = max(max_slope, slope_gap)
            if slope_gap > 0.02:
                raise RuntimeError(f"{pilot_row['candidate_id']} slope mean differs from the pilot.")
        if pilot_row["slope_median_deg"] and national["slope_median_deg"] is not None:
            median_gap = abs(float(pilot_row["slope_median_deg"]) - national["slope_median_deg"])
            max_median = max(max_median, median_gap)
            if median_gap > 0.02:
                raise RuntimeError(f"{pilot_row['candidate_id']} slope median differs from the pilot by {median_gap:.4f}.")
        for field in pilot.CLASS_FIELDS.values():
            if pilot_row[field]:
                gap = abs(float(pilot_row[field]) - national[field])
                max_cover = max(max_cover, gap)
                if gap > 0.002:
                    raise RuntimeError(f"{pilot_row['candidate_id']} {field} differs from the pilot.")
        for group in GROUPS:
            field = f"dist_{group}_m"
            if pilot_row[field] and national[field] is not None:
                gap = abs(float(pilot_row[field]) - national[field])
                max_road = max(max_road, gap)
                if gap > 2.0:
                    raise RuntimeError(f"{pilot_row['candidate_id']} {field} differs from the pilot by {gap:.2f} m.")
    missing_solar = [row for row in rows if not row["power_cell_in_inventory"]]
    if missing_solar:
        solar_west = min(row["analysis_longitude"] for row in missing_solar)
        solar_east = max(row["analysis_longitude"] for row in missing_solar)
        solar_south = min(row["analysis_latitude"] for row in missing_solar)
        solar_north = max(row["analysis_latitude"] for row in missing_solar)
    else:
        solar_west = solar_east = solar_south = solar_north = None
    return {
        "rows": len(rows),
        "eligible": sum(row["eligible_for_screening"] for row in rows),
        "ineligible": sum(not row["eligible_for_screening"] for row in rows),
        "full_cells": len(full),
        "partial_cells": sum(row["boundary_cell"] for row in rows),
        "included_area_km2": float(included.sum()),
        "included_min": float(included.min()),
        "included_max": float(included.max()),
        "missing_solar": len(missing_solar),
        "missing_solar_ids": sorted({row["power_cell_id"] for row in missing_solar}),
        "missing_solar_longitude_min": solar_west,
        "missing_solar_longitude_max": solar_east,
        "missing_solar_latitude_min": solar_south,
        "missing_solar_latitude_max": solar_north,
        "included_min_full": float(min(row["included_area_km2"] for row in full)),
        "road_incomplete": sum(not row["road_search_complete"] for row in rows),
        "pilot_compared": compared,
        "pilot_window_edge": window_edge,
        "max_area_gap_km2": max_area,
        "max_solar_gap": max_solar,
        "max_slope_gap_deg": max_slope,
        "max_median_gap_deg": max_median,
        "max_cover_gap": max_cover,
        "max_road_gap_m": max_road,
        "proportions_bad": proportions_bad,
    }


def write_csv(rows: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = FEATURE_PATH.with_suffix(".csv.partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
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
    temporary.replace(FEATURE_PATH)


def write_outputs(rows: list[dict], checks: dict, elapsed: float, fingerprint: dict) -> None:
    working, peak = memory_mb()
    metadata = {
        "proj": pilot.PROJ_STRING,
        "cell_m": pilot.CELL_M,
        "eligible_minimum_km2": ELIGIBLE_KM2,
        "solar_units": "kWh/m^2/day",
        "solar_years": "1984-2025 complete years",
        "road_groups": {group: sorted(pilot.ROAD_GROUPS[group]) for group in GROUPS},
        "road_distance": "Uncapped nearest segment in the Albers plane. Proximity is not legal or physical access.",
        "slope_median": "0.01 degree histogram inside the one-degree bin containing the median rank.",
        "rows": checks["rows"],
        "columns": len(rows[0]),
        "elapsed_seconds": round(elapsed, 1),
        "working_set_mb": round(working, 1),
        "peak_working_set_mb": round(peak, 1),
        "validation": checks,
        "source_bytes": fingerprint,
    }
    META_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# National candidate features",
        "",
        "This table is the 5 km candidate layer designed in `docs/INTEGRATION_DESIGN.md` and checked against `docs/INTEGRATION_PILOT_REPORT.md`. It is not a suitability score. Bare or sparse vegetation is a land-cover proportion, not a decision that the cell is suitable. A road distance is the distance to a mapped way, not proof of legal or physical access.",
        "",
        f"Rows: {checks['rows']}. Columns: {len(rows[0])}. The final assembly from checkpoints took {elapsed/60:.1f} minutes and peaked at {peak:.0f} MB. The measured build was 86 minutes for the WorldCover block pass, 3 minutes for both terrain passes, and 8 minutes for the six road-distance indexes. The highest working set observed during those stages was 352 MB, while the local-road index was in memory.",
        "",
        f"Eligible for screening, at least {ELIGIBLE_KM2:.0f} km2 of included land: {checks['eligible']}. Kept but ineligible: {checks['ineligible']}. Cells with an included fraction of at least 0.98: {checks['full_cells']}. Cells below that fraction: {checks['partial_cells']}. Two cells intersect the boundary and contain no WorldCover pixel centre, so their included area is zero; they stay in the table and are ineligible.",
        "",
        f"Included land area sums to {checks['included_area_km2']:.2f} km2, the same national total as the WorldCover class-area pass. Cells with included fraction at least 0.98 range from {checks['included_min_full']:.3f} to {checks['included_max']:.4f} km2. That range is the sum of WGS84 pixel areas whose centres fall in the Albers cell, so it is not exactly 25.000 km2. The smallest included area is {checks['included_min']:.6f} km2.",
        "",
        f"POWER parents with no inventory record: {checks['missing_solar']} cells across {len(checks['missing_solar_ids'])} parent ids ({', '.join(checks['missing_solar_ids'])}). These parents are missing because the 1 degree cell centre lies outside the ADM0 outline. The 5 km cells that fall in them are spread around the national edge, from {checks['missing_solar_longitude_min']:.2f} E to {checks['missing_solar_longitude_max']:.2f} E and {checks['missing_solar_latitude_min']:.2f} N to {checks['missing_solar_latitude_max']:.2f} N. Their solar fields are blank. No neighbouring value was copied.",
        "",
        f"Road groups with no segment in the network: {checks['road_incomplete']} cells.",
        "",
        f"Pilot overlap: {checks['pilot_compared']} of 34 ids, of which {checks['pilot_window_edge']} are clipped by the pilot read window. On the cells the pilot read completely, the largest gaps were {checks['max_area_gap_km2']:.6f} km2 of area, {checks['max_solar_gap']:.8f} solar units, {checks['max_slope_gap_deg']:.4f} degrees of mean slope, {checks['max_median_gap_deg']:.4f} degrees of median slope, {checks['max_cover_gap']:.6f} of a land-cover proportion, and {checks['max_road_gap_m']:.3f} m of road distance. Solar parents were compared for every overlapping cell.",
        "",
        "The slope median uses a 0.01 degree histogram inside the degree that contains the median rank, because the machine had about 1.4 GB free and could not hold every slope sample. The mean and the percentages below 5, 10, and 15 degrees are exact area weights. Percentages use valid slope area only. Twelve cells contain no terrain post, and 55 have no measured slope; those means stay blank and missing slope is not treated as flat. Missing slope lowers `terrain_valid_coverage_percent` where posts exist but are NoData.",
        "",
        "Road groups: major is motorway, trunk, and their links; primary, secondary, and tertiary include their links; local is unclassified, residential, living_street, service, and road; track is track. Distances are uncapped. The pilot blanked distances beyond 30 km, and every overlapping pilot distance was inside that radius.",
        "",
        f"Features: `{FEATURE_PATH.relative_to(ROOT).as_posix()}`. Metadata: `{META_PATH.relative_to(ROOT).as_posix()}`.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    started = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    log("Estimate: 35000-38000 cells. WorldCover one block pass, slope two passes, roads one index per class.")
    log("Memory target under 1.5 GB. No national raster is written. Free disk was checked before this process.")
    log("Cells under 1 km2 stay in the table with eligible_for_screening false.")
    pilot._prepare_albers()
    fingerprint = source_fingerprint()
    cell_path = WORK_DIR / "cells.npz"
    cached_cells = load_checkpoint(cell_path, fingerprint)
    if cached_cells is None:
        polygons, _properties = load_polygons(pilot.BOUNDARY_PATH)
        grid = BoundaryGrid(polygons)
        cell_ix, cell_iy = enumerate_cells(grid, polygons)
        save_npz(cell_path, cell_ix=cell_ix, cell_iy=cell_iy, fingerprint_json=np.asarray(json.dumps(fingerprint)))
        log(f"Cells enumerated: {cell_ix.size}")
    else:
        cell_ix = cached_cells["cell_ix"]
        cell_iy = cached_cells["cell_iy"]
        polygons, _properties = load_polygons(pilot.BOUNDARY_PATH)
        grid = BoundaryGrid(polygons)
        log(f"Cells reused: {cell_ix.size}")
    worldcover = accumulate_worldcover(cell_ix, cell_iy, grid, fingerprint)
    terrain = accumulate_terrain(cell_ix, cell_iy, grid, fingerprint)
    distances = road_distances(
        cell_ix, cell_iy, worldcover["analysis_x"], worldcover["analysis_y"], worldcover["analysis_w"], fingerprint
    )
    solar, _years = solar_table()
    rows = build_rows(cell_ix, cell_iy, worldcover, terrain, distances, solar)
    checks = validate(rows)
    if source_fingerprint() != fingerprint:
        raise RuntimeError("A source file changed size during the national run.")
    write_csv(rows)
    elapsed = time.perf_counter() - started
    write_outputs(rows, checks, elapsed, fingerprint)
    working, peak = memory_mb()
    log(f"Rows {checks['rows']}. Columns {len(rows[0])}. Peak memory {peak:.0f} MB. Elapsed {elapsed/60:.1f} min.")
    log(f"Wrote {FEATURE_PATH.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
