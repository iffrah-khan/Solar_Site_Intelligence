"""Mosaic the extracted SRTMGL3 tiles and clip them to Pakistan.

HGT files do not store a CRS. SRTM posts are point elevations on a WGS84
graticule. This module places each post so the GeoTIFF pixel center is that
post, at the native 1/1200-degree spacing. Adjacent tiles share their edge
posts, and those posts occupy one pixel, not two.

    .venv\\Scripts\\python.exe src\\solar_site\\srtm_mosaic.py

Valid GeoTIFFs are kept on a rerun. The HGT files and ZIP archives are not
modified. Slope is not calculated.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.mask import mask as raster_mask
from rasterio.transform import from_origin, xy
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = ROOT / "data" / "interim" / "srtm" / "srtm_extraction_inventory.csv"
BOUNDARY_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0.geojson"
HGT_DIR = ROOT / "data" / "interim" / "srtm" / "hgt"
OUT_DIR = ROOT / "data" / "processed" / "srtm"
TERRAIN_DIR = ROOT / "outputs" / "terrain"
REPORT_PATH = ROOT / "docs" / "SRTM_MOSAIC_REPORT.md"
MOSAIC_PATH = OUT_DIR / "srtmgl3_pakistan_mosaic.tif"
CLIP_PATH = OUT_DIR / "srtmgl3_pakistan_clip.tif"
SIDE = 1201
STEPS = SIDE - 1
SPACING = 1.0 / STEPS
NODATA = -32768
CRS_WGS84 = CRS.from_epsg(4326)
MIN_FREE_BYTES = 2_000_000_000


def load_inventory() -> list[dict[str, str]]:
    with INVENTORY_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 118:
        raise RuntimeError(f"Expected 118 extracted tiles, found {len(rows)}.")
    if any(row["validation_status"] != "passed" for row in rows):
        raise RuntimeError("The extraction inventory contains a tile that did not pass.")
    return rows


def load_boundary() -> dict:
    payload = json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))
    features = payload.get("features") or []
    if len(features) != 1:
        raise RuntimeError("Expected one Pakistan ADM0 feature.")
    geometry = features[0].get("geometry") or {}
    if geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise RuntimeError("The Pakistan boundary is not a polygon.")
    return geometry


def grid_limits(rows: list[dict[str, str]]) -> tuple[int, int, int, int]:
    south = min(int(row["latitude_south"]) for row in rows)
    north = max(int(row["latitude_north"]) for row in rows)
    west = min(int(row["longitude_west"]) for row in rows)
    east = max(int(row["longitude_east"]) for row in rows)
    return south, north, west, east


def mosaic_shape(south: int, north: int, west: int, east: int) -> tuple[int, int]:
    return (north - south) * STEPS + 1, (east - west) * STEPS + 1


def mosaic_transform(north: int, west: int):
    """Upper-left pixel corner, so the pixel center is the SRTM post."""
    half = SPACING / 2.0
    return from_origin(west - half, north + half, SPACING, SPACING)


def destination_window(tile: dict[str, str], north: int, west: int) -> Window:
    tile_north = int(tile["latitude_north"])
    tile_west = int(tile["longitude_west"])
    row0 = (north - tile_north) * STEPS
    col0 = (tile_west - west) * STEPS
    return Window(col0, row0, SIDE, SIDE)


def read_hgt(tile_id: str) -> np.ndarray:
    path = HGT_DIR / f"{tile_id}.hgt"
    grid = np.fromfile(path, dtype=">i2")
    if grid.size != SIDE * SIDE:
        raise ValueError(f"{tile_id} does not contain {SIDE * SIDE} posts")
    return grid.reshape((SIDE, SIDE))


def compare_edges(rows: list[dict[str, str]]) -> dict[str, int]:
    """Compare shared edge posts. A difference is reported, not averaged."""
    index = {(int(row["latitude_south"]), int(row["longitude_west"])): row["tile_id"] for row in rows}
    compared = 0
    mismatched = 0
    max_abs = 0
    for (south, west), tile_id in index.items():
        grid = read_hgt(tile_id)
        east_id = index.get((south, west + 1))
        if east_id is not None:
            neighbor = read_hgt(east_id)
            left = grid[:, -1].astype(np.int32)
            right = neighbor[:, 0].astype(np.int32)
            delta = np.abs(left - right)
            compared += int(delta.size)
            mismatched += int(np.count_nonzero(delta))
            max_abs = max(max_abs, int(delta.max()))
        north_id = index.get((south + 1, west))
        if north_id is not None:
            neighbor = read_hgt(north_id)
            bottom = grid[0, :].astype(np.int32)
            top = neighbor[-1, :].astype(np.int32)
            delta = np.abs(bottom - top)
            compared += int(delta.size)
            mismatched += int(np.count_nonzero(delta))
            max_abs = max(max_abs, int(delta.max()))
    return {"compared_posts": compared, "mismatched_posts": mismatched, "max_abs_metres": max_abs}


def profile_for(height: int, width: int, transform) -> dict:
    return {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "int16",
        "crs": CRS_WGS84,
        "transform": transform,
        "nodata": NODATA,
        "compress": "deflate",
        "predictor": 2,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "BIGTIFF": "IF_SAFER",
    }


def write_mosaic(rows: list[dict[str, str]], south: int, north: int, west: int, east: int) -> None:
    height, width = mosaic_shape(south, north, west, east)
    transform = mosaic_transform(north, west)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = OUT_DIR / "srtmgl3_pakistan_mosaic.partial.tif"
    if temporary.exists():
        temporary.unlink()
    with rasterio.open(temporary, "w+", **profile_for(height, width, transform)) as dataset:
        dataset.update_tags(AREA_OR_POINT="Point")
        # A new GeoTIFF is not filled with the NoData value. Unwritten cells
        # would otherwise become 0 m, which is a real elevation.
        fill = np.full((512, 512), np.int16(NODATA), dtype=np.int16)
        for _, window in dataset.block_windows(1):
            dataset.write(fill[: int(window.height), : int(window.width)], 1, window=window)
        for tile in rows:
            grid = read_hgt(tile["tile_id"])
            window = destination_window(tile, north, west)
            current = dataset.read(1, window=window)
            empty = current == np.int16(NODATA)
            merged = current.copy()
            merged[empty] = grid[empty]
            dataset.write(merged, 1, window=window)
    temporary.replace(MOSAIC_PATH)


def write_clip(geometry: dict) -> None:
    temporary = OUT_DIR / "srtmgl3_pakistan_clip.partial.tif"
    if temporary.exists():
        temporary.unlink()
    with rasterio.open(MOSAIC_PATH) as source:
        clipped, transform = raster_mask(source, [geometry], crop=True, nodata=NODATA, filled=True)
        profile = profile_for(clipped.shape[1], clipped.shape[2], transform)
        with rasterio.open(temporary, "w", **profile) as dataset:
            dataset.update_tags(AREA_OR_POINT="Point")
            dataset.write(clipped)
    temporary.replace(CLIP_PATH)


def center_of(dataset: rasterio.DatasetReader, row: int, col: int) -> tuple[float, float]:
    lon, lat = xy(dataset.transform, row, col, offset="center")
    return float(lon), float(lat)


def raster_is_valid(path: Path, *, expect_shape: tuple[int, int] | None, west: int, north: int) -> bool:
    if not path.is_file():
        return False
    try:
        with rasterio.open(path) as dataset:
            if dataset.crs != CRS_WGS84:
                return False
            if dataset.count != 1 or dataset.dtypes[0] != "int16":
                return False
            if dataset.nodata != NODATA:
                return False
            if dataset.tags().get("AREA_OR_POINT") != "Point":
                return False
            if abs(dataset.transform.a - SPACING) > 1e-12 or abs(dataset.transform.e + SPACING) > 1e-12:
                return False
            if expect_shape is not None and (dataset.height, dataset.width) != expect_shape:
                return False
            lon, lat = center_of(dataset, 0, 0)
            if expect_shape is not None and (abs(lon - west) > 1e-9 or abs(lat - north) > 1e-9):
                return False
    except (OSError, rasterio.RasterioIOError):
        return False
    return True


def window_stats(path: Path) -> dict[str, int]:
    low = None
    high = None
    valid = 0
    voids = 0
    with rasterio.open(path) as dataset:
        for _, window in dataset.block_windows(1):
            block = dataset.read(1, window=window)
            missing = block == np.int16(NODATA)
            voids += int(missing.sum())
            values = block[~missing]
            if values.size == 0:
                continue
            valid += int(values.size)
            block_low = int(values.min())
            block_high = int(values.max())
            low = block_low if low is None else min(low, block_low)
            high = block_high if high is None else max(high, block_high)
    return {
        "valid_posts": valid,
        "nodata_posts": voids,
        "elevation_min_m": -32768 if low is None else low,
        "elevation_max_m": -32768 if high is None else high,
    }


def check_mosaic_seam(rows: list[dict[str, str]], north: int, west: int) -> dict[str, int]:
    """Read one shared edge back from the mosaic and compare it with both HGT files."""
    index = {(int(row["latitude_south"]), int(row["longitude_west"])): row for row in rows}
    pair = next(
        ((south, lon), index[(south, lon + 1)])
        for south, lon in index
        if (south, lon + 1) in index
    )
    left = index[pair[0]]
    right = pair[1]
    window = destination_window(left, north, west)
    with rasterio.open(MOSAIC_PATH) as dataset:
        seam = dataset.read(1, window=Window(window.col_off + SIDE - 1, window.row_off, 1, SIDE))[:, 0]
    hgt_left = read_hgt(left["tile_id"])[:, -1]
    hgt_right = read_hgt(right["tile_id"])[:, 0]
    return {
        "seam_tile": left["tile_id"],
        "neighbor_tile": right["tile_id"],
        "matches_both_sources": int(np.array_equal(seam, hgt_left) and np.array_equal(seam, hgt_right)),
    }


def write_figures(stats: dict[str, int]) -> None:
    TERRAIN_DIR.mkdir(parents=True, exist_ok=True)
    with rasterio.open(CLIP_PATH) as dataset:
        preview_height = max(1, dataset.height // 20)
        preview_width = max(1, dataset.width // 20)
        preview = dataset.read(
            1,
            out_shape=(preview_height, preview_width),
            resampling=Resampling.nearest,
        )
        bounds = dataset.bounds
    masked = np.ma.masked_equal(preview, NODATA)
    figure, axis = plt.subplots(figsize=(8.5, 7.5))
    image = axis.imshow(
        masked,
        cmap="terrain",
        vmin=stats["elevation_min_m"],
        vmax=stats["elevation_max_m"],
        origin="upper",
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        interpolation="nearest",
    )
    axis.set_title("Pakistan SRTMGL3 elevation (display subsample)")
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    figure.colorbar(image, ax=axis, label="Elevation (m)")
    figure.tight_layout()
    figure.savefig(TERRAIN_DIR / "01_clipped_elevation.png", dpi=140)
    plt.close(figure)

    shift = 100
    counts = np.zeros(9101, dtype=np.int64)
    with rasterio.open(CLIP_PATH) as dataset:
        for _, window in dataset.block_windows(1):
            block = dataset.read(1, window=window)
            values = block[(block != np.int16(NODATA)) & (block >= -shift) & (block <= 9000)]
            if values.size:
                counts += np.bincount(values.astype(np.int32) + shift, minlength=9101)
    figure, axis = plt.subplots(figsize=(8.5, 4.5))
    metres = np.arange(-shift, 9001)
    axis.fill_between(metres, counts, step="mid", color="#2f6f4e")
    axis.set_xlim(stats["elevation_min_m"] - 10, min(9000, stats["elevation_max_m"] + 50))
    axis.set_xlabel("Elevation (m)")
    axis.set_ylabel("Posts")
    axis.set_title(f"Clipped elevation counts, including values below sea level (minimum {stats['elevation_min_m']} m)")
    figure.tight_layout()
    figure.savefig(TERRAIN_DIR / "02_elevation_histogram.png", dpi=140)
    plt.close(figure)


def write_report(
    south: int,
    north: int,
    west: int,
    east: int,
    mosaic_stats: dict[str, int],
    clip_stats: dict[str, int],
    edges: dict[str, int],
    seam: dict[str, int],
) -> None:
    mosaic_shape_text = mosaic_shape(south, north, west, east)
    with rasterio.open(CLIP_PATH) as dataset:
        clip_shape = (dataset.height, dataset.width)
        clip_bounds = dataset.bounds
    lines = [
        "# SRTM mosaic",
        "",
        "The HGT files stay in `data/interim/srtm/hgt/`. This step builds one elevation grid and then keeps only the posts inside Pakistan. Slope is not calculated.",
        "",
        "## Libraries",
        "",
        "Rasterio 1.5.2 was installed from the Windows wheel `rasterio-1.5.2-cp312-cp312-win_amd64`. It matches this project's Python 3.12.10 64-bit interpreter and includes GDAL. A separate GDAL or PyProj package was not required. Rasterio is used to store the WGS84 coordinate reference, the post spacing, and the Pakistan clip. NumPy still reads the headerless HGT grids.",
        "",
        "## How the posts are placed",
        "",
        f"The 118 tiles cover {south}–{north}°N and {west}–{east}°E, but they do not fill that rectangle. The mosaic has one cell for every SRTM post in that frame: {mosaic_shape_text[0]} rows by {mosaic_shape_text[1]} columns. Spacing stays 1/1200 degree. Nothing was interpolated.",
        "",
        "An HGT value is a point sample, not a square average. The GeoTIFF uses WGS84 (EPSG:4326), which is the horizontal datum SRTM publishes, and `AREA_OR_POINT=Point`. The center of each pixel is the post. The northwest post is exactly "
        f"{north}°N, {west}°E. Elevations are metres. Cells with no SRTM post, and cells outside Pakistan after clipping, are -32768. That marker was not found inside the extracted tiles, so it does not replace a measured elevation.",
        "",
        "Adjacent tiles both store the posts on their shared edge. Those two copies refer to the same location. The mosaic gives that location one pixel. "
        f"Compared shared posts: {edges['compared_posts']}. Posts that disagreed: {edges['mismatched_posts']}. "
        f"Largest absolute difference: {edges['max_abs_metres']} m. "
        "Where the copies agree, either copy can be stored. They are not averaged and the edge is not repeated.",
        "",
        f"A seam read back from the mosaic between `{seam['seam_tile']}` and `{seam['neighbor_tile']}` matches both source edges: {bool(seam['matches_both_sources'])}.",
        "",
        "## Clip",
        "",
        "The clip uses `data/raw/boundaries/geoboundaries_PAK_ADM0.geojson`, the same ADM0 polygon used for the NASA POWER cells. A post is kept when its center lies inside that polygon. Posts outside it become -32768. Negative elevations inside the polygon are kept.",
        "",
        "## Outputs",
        "",
        f"Unclipped mosaic: `{MOSAIC_PATH.relative_to(ROOT).as_posix()}` ({MOSAIC_PATH.stat().st_size} bytes), {mosaic_shape_text[0]} by {mosaic_shape_text[1]}. Valid posts: {mosaic_stats['valid_posts']}. NoData posts: {mosaic_stats['nodata_posts']}. Elevation {mosaic_stats['elevation_min_m']} to {mosaic_stats['elevation_max_m']} m.",
        "",
        f"Pakistan clip: `{CLIP_PATH.relative_to(ROOT).as_posix()}` ({CLIP_PATH.stat().st_size} bytes), {clip_shape[0]} by {clip_shape[1]}. Bounds {clip_bounds.left:.6f}–{clip_bounds.right:.6f}°E, {clip_bounds.bottom:.6f}–{clip_bounds.top:.6f}°N. Valid posts: {clip_stats['valid_posts']}. NoData posts: {clip_stats['nodata_posts']}. Elevation {clip_stats['elevation_min_m']} to {clip_stats['elevation_max_m']} m.",
        "",
        "Display figures, made by taking nearest posts rather than interpolating a new elevation grid: `outputs/terrain/01_clipped_elevation.png` and `outputs/terrain/02_elevation_histogram.png`.",
        "",
        "## Limits",
        "",
        "The rectangle contains one-degree squares that were not downloaded because they do not intersect Pakistan. Those posts are NoData in the mosaic. The clip is still a rectangle on disk; cells outside the boundary are NoData, not removed from the array. The figures are reduced for display. The GeoTIFF files keep the 3 arc-second posts.",
        "",
        "Rerunning this script keeps a GeoTIFF that already has the expected shape, CRS, spacing, NoData value, and point georeference.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = load_inventory()
    geometry = load_boundary()
    south, north, west, east = grid_limits(rows)
    shape = mosaic_shape(south, north, west, east)
    needed = shape[0] * shape[1] * 2 * 2
    free = shutil.disk_usage(ROOT).free
    if free < max(MIN_FREE_BYTES, needed):
        raise RuntimeError(f"Free space is {free} bytes. Mosaic was not started.")
    print(f"Free space {free / 1e9:.2f} GB. Mosaic grid {shape[0]} by {shape[1]}.", flush=True)
    edges = compare_edges(rows)
    print(
        f"Shared posts compared {edges['compared_posts']}, disagreements {edges['mismatched_posts']}.",
        flush=True,
    )
    if not raster_is_valid(MOSAIC_PATH, expect_shape=shape, west=west, north=north):
        print("Writing mosaic.", flush=True)
        write_mosaic(rows, south, north, west, east)
    if not raster_is_valid(CLIP_PATH, expect_shape=None, west=west, north=north):
        print("Clipping to the Pakistan boundary.", flush=True)
        write_clip(geometry)
    if not raster_is_valid(MOSAIC_PATH, expect_shape=shape, west=west, north=north):
        raise RuntimeError("The mosaic failed validation.")
    if not raster_is_valid(CLIP_PATH, expect_shape=None, west=west, north=north):
        raise RuntimeError("The clipped raster failed validation.")
    seam = check_mosaic_seam(rows, north, west)
    mosaic_stats = window_stats(MOSAIC_PATH)
    clip_stats = window_stats(CLIP_PATH)
    write_figures(clip_stats)
    write_report(south, north, west, east, mosaic_stats, clip_stats, edges, seam)
    print(f"Mosaic: {MOSAIC_PATH.relative_to(ROOT).as_posix()} {shape[0]}x{shape[1]} {MOSAIC_PATH.stat().st_size} bytes")
    print(f"Clip: {CLIP_PATH.relative_to(ROOT).as_posix()} {CLIP_PATH.stat().st_size} bytes")
    print(f"Edge mismatches: {edges['mismatched_posts']} of {edges['compared_posts']}")
    print(f"Seam matches sources: {bool(seam['matches_both_sources'])}")
    print(f"Clip elevation m: {clip_stats['elevation_min_m']} to {clip_stats['elevation_max_m']}")


if __name__ == "__main__":
    main()
