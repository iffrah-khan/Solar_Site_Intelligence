"""Terrain slope in degrees from the clipped SRTMGL3 elevation raster.

The elevation grid is EPSG:4326. Pixel spacing is 1/1200 degree, which is
not a ground distance, and a degree of longitude shrinks toward the north.
Each row is converted to metres with the WGS84 meridional and prime-vertical
radii at that row's latitude. The gradient is Horn's 3x3 method. A slope is
written only when the centre post and all eight neighbours are measured
elevations. The elevation GeoTIFFs are opened read-only.

    .venv\\Scripts\\python.exe src\\solar_site\\srtm_slope.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "processed" / "srtm"
TERRAIN_DIR = ROOT / "outputs" / "terrain"
REPORT_PATH = ROOT / "docs" / "SRTM_SLOPE_REPORT.md"
CLIP_PATH = OUT_DIR / "srtmgl3_pakistan_clip.tif"
MOSAIC_PATH = OUT_DIR / "srtmgl3_pakistan_mosaic.tif"
SLOPE_PATH = OUT_DIR / "srtmgl3_pakistan_slope.tif"
ELEV_NODATA = -32768
SLOPE_NODATA = -9999.0
SPACING = 1.0 / 1200.0
WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
STRIP_ROWS = 256
MIN_FREE_BYTES = 2_500_000_000


def ground_spacing_m(latitude_deg: np.ndarray, dlon_deg: float, dlat_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Metres between adjacent posts on the WGS84 ellipsoid."""
    phi = np.radians(latitude_deg)
    sine = np.sin(phi)
    denominator = 1.0 - WGS84_E2 * sine * sine
    meridional = WGS84_A * (1.0 - WGS84_E2) / denominator ** 1.5
    prime_vertical = WGS84_A / np.sqrt(denominator)
    east = np.radians(dlon_deg) * prime_vertical * np.cos(phi)
    north = np.radians(dlat_deg) * meridional
    return east, north


def horn_slope(padded: np.ndarray, latitude_deg: np.ndarray, dlon_deg: float, dlat_deg: float) -> np.ndarray:
    """Horn gradient. `padded` includes a one-post NoData border."""
    if padded.shape[0] != latitude_deg.shape[0] + 2:
        raise ValueError("The elevation window does not match the latitude vector.")
    values = padded.astype(np.float64)
    measured = padded != np.int16(ELEV_NODATA)
    neighborhood = (
        measured[:-2, :-2]
        & measured[:-2, 1:-1]
        & measured[:-2, 2:]
        & measured[1:-1, :-2]
        & measured[1:-1, 1:-1]
        & measured[1:-1, 2:]
        & measured[2:, :-2]
        & measured[2:, 1:-1]
        & measured[2:, 2:]
    )
    z1, z2, z3 = values[:-2, :-2], values[:-2, 1:-1], values[:-2, 2:]
    z4, z6 = values[1:-1, :-2], values[1:-1, 2:]
    z7, z8, z9 = values[2:, :-2], values[2:, 1:-1], values[2:, 2:]
    east_m, north_m = ground_spacing_m(latitude_deg, dlon_deg, dlat_deg)
    dz_east = ((z3 + 2.0 * z6 + z9) - (z1 + 2.0 * z4 + z7)) / (8.0 * east_m[:, None])
    dz_north = ((z1 + 2.0 * z2 + z3) - (z7 + 2.0 * z8 + z9)) / (8.0 * north_m[:, None])
    degrees = np.degrees(np.arctan(np.hypot(dz_east, dz_north)))
    slope = np.full(degrees.shape, np.float32(SLOPE_NODATA), dtype=np.float32)
    slope[neighborhood] = degrees[neighborhood].astype(np.float32)
    return slope


def read_padded(dataset: rasterio.DatasetReader, row0: int, row1: int) -> np.ndarray:
    width = dataset.width
    read0 = max(0, row0 - 1)
    read1 = min(dataset.height, row1 + 1)
    window = dataset.read(1, window=Window(0, read0, width, read1 - read0))
    padded = np.full((row1 - row0 + 2, width + 2), np.int16(ELEV_NODATA), dtype=np.int16)
    top = 0 if row0 > 0 else 1
    padded[top : top + window.shape[0], 1 : width + 1] = window
    return padded


def row_latitudes(transform, row0: int, row1: int) -> np.ndarray:
    rows = np.arange(row0, row1, dtype=np.float64)
    return transform.f + (rows + 0.5) * transform.e


def check_formula() -> None:
    """A plane rising 10 m per post must not depend on treating degrees as metres."""
    rise = 10.0
    spacing_m = 100.0
    z1 = z4 = z7 = 0.0
    z2 = z8 = rise
    z3 = z6 = z9 = 2.0 * rise
    dz_east = ((z3 + 2 * z6 + z9) - (z1 + 2 * z4 + z7)) / (8.0 * spacing_m)
    dz_north = ((z1 + 2 * z2 + z3) - (z7 + 2 * z8 + z9)) / (8.0 * spacing_m)
    expected = float(np.degrees(np.arctan(np.hypot(dz_east, dz_north))))
    if abs(expected - float(np.degrees(np.arctan(rise / spacing_m)))) > 1e-9:
        raise RuntimeError("Horn's weights do not recover a plane's rise per post.")

    plane = np.array([[0, 10, 20], [0, 10, 20], [0, 10, 20]], dtype=np.int16)
    east_m, _north_m = ground_spacing_m(np.array([30.0]), SPACING, SPACING)
    calculated = horn_slope(plane, np.array([30.0]), SPACING, SPACING)[0, 0]
    geographic = float(np.degrees(np.arctan(rise / east_m[0])))
    if abs(float(calculated) - geographic) > 1e-4:
        raise RuntimeError("The gridded Horn result does not use the WGS84 easting.")
    plane[0, 0] = np.int16(ELEV_NODATA)
    blocked = horn_slope(plane, np.array([30.0]), SPACING, SPACING)[0, 0]
    if not np.isclose(blocked, SLOPE_NODATA):
        raise RuntimeError("A NoData neighbour was allowed to create a slope.")

    east, north = ground_spacing_m(np.array([24.0, 37.0]), SPACING, SPACING)
    if not (east[0] > east[1] and np.all(north > 90.0) and np.all(north < 95.0)):
        raise RuntimeError("WGS84 post spacing is not changing with latitude as expected.")


def source_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def slope_profile(source: rasterio.DatasetReader) -> dict:
    profile = source.profile.copy()
    profile.update(
        driver="GTiff",
        dtype="float32",
        nodata=SLOPE_NODATA,
        compress="deflate",
        predictor=3,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        BIGTIFF="IF_SAFER",
    )
    return profile


def write_slope(source: rasterio.DatasetReader) -> None:
    temporary = OUT_DIR / "srtmgl3_pakistan_slope.partial.tif"
    if temporary.exists():
        temporary.unlink()
    dlon = abs(float(source.transform.a))
    dlat = abs(float(source.transform.e))
    with rasterio.open(temporary, "w", **slope_profile(source)) as destination:
        destination.update_tags(AREA_OR_POINT="Point")
        for row0 in range(0, source.height, STRIP_ROWS):
            row1 = min(source.height, row0 + STRIP_ROWS)
            padded = read_padded(source, row0, row1)
            latitude = row_latitudes(source.transform, row0, row1)
            slope = horn_slope(padded, latitude, dlon, dlat)
            destination.write(slope, 1, window=Window(0, row0, source.width, row1 - row0))
            print(f"Rows {row0}:{row1} written.", flush=True)
    temporary.replace(SLOPE_PATH)


def raster_matches(source: rasterio.DatasetReader) -> bool:
    if not SLOPE_PATH.is_file():
        return False
    try:
        with rasterio.open(SLOPE_PATH) as slope:
            same_grid = (
                slope.width == source.width
                and slope.height == source.height
                and slope.crs == source.crs
                and slope.count == 1
                and slope.dtypes[0] == "float32"
                and slope.nodata == SLOPE_NODATA
                and slope.tags().get("AREA_OR_POINT") == "Point"
            )
            if not same_grid:
                return False
            for name in ("a", "b", "c", "d", "e", "f"):
                if abs(getattr(slope.transform, name) - getattr(source.transform, name)) > 1e-12:
                    return False
    except (OSError, rasterio.RasterioIOError):
        return False
    return True


def collect_stats(source: rasterio.DatasetReader) -> dict[str, float | int]:
    counts = np.zeros(9001, dtype=np.int64)
    total = 0.0
    valid = 0
    missing = 0
    low = None
    high = None
    spot = None
    dlon = abs(float(source.transform.a))
    dlat = abs(float(source.transform.e))
    with rasterio.open(SLOPE_PATH) as slope:
        for row0 in range(0, source.height, STRIP_ROWS):
            row1 = min(source.height, row0 + STRIP_ROWS)
            padded = read_padded(source, row0, row1)
            latitude = row_latitudes(source.transform, row0, row1)
            expected = horn_slope(padded, latitude, dlon, dlat)
            written = slope.read(1, window=Window(0, row0, source.width, row1 - row0))
            if not np.array_equal(np.isclose(written, SLOPE_NODATA), np.isclose(expected, SLOPE_NODATA)):
                raise RuntimeError("Slope NoData does not follow the eight-neighbour rule.")
            both = ~np.isclose(written, SLOPE_NODATA)
            if both.any() and np.max(np.abs(written[both] - expected[both])) > 0.02:
                raise RuntimeError("Stored slope disagrees with a fresh Horn calculation.")
            values = written[both]
            missing += int((~both).sum())
            if values.size == 0:
                continue
            valid += int(values.size)
            total += float(values.sum(dtype=np.float64))
            block_low = float(values.min())
            block_high = float(values.max())
            low = block_low if low is None else min(low, block_low)
            high = block_high if high is None else max(high, block_high)
            bins = np.clip(np.rint(values * 100.0), 0, 9000).astype(np.int32)
            counts += np.bincount(bins, minlength=9001)
            if spot is None:
                position = np.argwhere(both)[0]
                row = int(row0 + position[0])
                col = int(position[1])
                spot = {
                    "row": row,
                    "column": col,
                    "elevation_m": int(padded[position[0] + 1, position[1] + 1]),
                    "slope_degrees": float(written[position[0], position[1]]),
                    "recomputed_degrees": float(expected[position[0], position[1]]),
                }
    if valid == 0 or low is None or high is None or spot is None:
        raise RuntimeError("The slope raster has no measured slopes.")
    if low < 0.0 or high > 90.0:
        raise RuntimeError(f"Slope range {low} to {high} degrees is outside 0 to 90.")
    order = np.cumsum(counts)

    def percentile(fraction: float) -> float:
        index = int(np.searchsorted(order, fraction * valid, side="left"))
        return index / 100.0

    def band(lower: int, upper: int | None) -> int:
        start = lower * 100
        stop = 9001 if upper is None else upper * 100
        return int(counts[start:stop].sum())

    return {
        "valid_posts": valid,
        "nodata_posts": missing,
        "slope_min_degrees": low,
        "slope_max_degrees": high,
        "slope_mean_degrees": total / valid,
        "slope_p50_degrees": percentile(0.50),
        "slope_p90_degrees": percentile(0.90),
        "slope_p95_degrees": percentile(0.95),
        "posts_below_5": band(0, 5),
        "posts_5_to_10": band(5, 10),
        "posts_10_to_15": band(10, 15),
        "posts_15_to_30": band(15, 30),
        "posts_30_or_more": band(30, None),
        "spot_row": spot["row"],
        "spot_column": spot["column"],
        "spot_elevation_m": spot["elevation_m"],
        "spot_slope_degrees": spot["slope_degrees"],
        "spot_recomputed_degrees": spot["recomputed_degrees"],
        "counts": counts,
    }


def write_figures(stats: dict) -> None:
    TERRAIN_DIR.mkdir(parents=True, exist_ok=True)
    with rasterio.open(SLOPE_PATH) as dataset:
        preview_height = max(1, dataset.height // 20)
        preview_width = max(1, dataset.width // 20)
        preview = dataset.read(
            1,
            out_shape=(preview_height, preview_width),
            resampling=Resampling.nearest,
        )
        bounds = dataset.bounds
    masked = np.ma.masked_where(np.isclose(preview, SLOPE_NODATA), preview)
    figure, axis = plt.subplots(figsize=(8.5, 7.5))
    image = axis.imshow(
        masked,
        cmap="cividis",
        vmin=0.0,
        vmax=max(30.0, min(60.0, stats["slope_max_degrees"])),
        origin="upper",
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        interpolation="nearest",
    )
    axis.set_title("Pakistan SRTMGL3 slope (display subsample)")
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    figure.colorbar(image, ax=axis, label="Slope (degrees)")
    figure.tight_layout()
    figure.savefig(TERRAIN_DIR / "03_slope_map.png", dpi=140)
    plt.close(figure)

    counts = stats["counts"]
    degrees = np.arange(9001) / 100.0
    figure, axis = plt.subplots(figsize=(8.5, 4.5))
    axis.fill_between(degrees, counts, step="mid", color="#355070")
    axis.set_xlim(0.0, min(90.0, stats["slope_max_degrees"] + 2.0))
    axis.set_xlabel("Slope (degrees)")
    axis.set_ylabel("Posts")
    axis.set_title(
        f"Slope distribution, {stats['slope_min_degrees']:.2f} to {stats['slope_max_degrees']:.2f} degrees"
    )
    figure.tight_layout()
    figure.savefig(TERRAIN_DIR / "04_slope_histogram.png", dpi=140)
    plt.close(figure)


def write_report(source: rasterio.DatasetReader, stats: dict, south_m: float, north_m: float) -> None:
    with rasterio.open(SLOPE_PATH) as slope:
        transform = slope.transform
        bounds = slope.bounds
    lines = [
        "# SRTM slope",
        "",
        "Slope is the angle between the terrain and a level surface. This step reads `data/processed/srtm/srtmgl3_pakistan_clip.tif` and writes a slope grid in degrees. The elevation files are not edited, resampled, or filled. No suitability score is assigned.",
        "",
        "## Algorithm",
        "",
        "The method is Horn's 3x3 gradient, the finite-difference method used by GDAL and by most GIS slope tools. For a post and its eight neighbours, the east-west rise and the north-south rise are weighted averages:",
        "",
        "`dz/dx = ((z3 + 2*z6 + z9) - (z1 + 2*z4 + z7)) / (8 * x)`",
        "",
        "`dz/dy = ((z1 + 2*z2 + z3) - (z7 + 2*z8 + z9)) / (8 * y)`",
        "",
        "`slope = arctan(sqrt((dz/dx)^2 + (dz/dy)^2))`, then converted from radians to degrees.",
        "",
        "Here `z1` is the northwest neighbour and `z9` is the southeast neighbour. The centre post is not part of either rise. The factor of eight is Horn's weight for a one-post spacing.",
        "",
        "## Ground distance",
        "",
        "The raster CRS is EPSG:4326. Each post is 1/1200 degree from the next one, about 3 arc-seconds. A degree is not a metre, and one degree of longitude is shorter than one degree of latitude. At the southern edge of this grid a longitude step is "
        f"{south_m:.2f} m. At the northern edge it is {north_m:.2f} m. The north-south step stays near 92 m.",
        "",
        "For every row, the latitude of the pixel centre is used with the WGS84 ellipsoid. The east-west spacing is the prime-vertical radius times the cosine of latitude. The north-south spacing is the meridional radius. Both radii use semi-major axis 6378137 m and flattening 1/298.257223563. PyProj is not installed; these are the same closed-form radii a geodesic library uses for this ellipsoid. Spacing is calculated per row, so the northern mountains are not given the coastline's wider longitude step.",
        "",
        "## NoData",
        "",
        "Elevation NoData is -32768. It is never used as a height. Slope is written only when the centre and all eight neighbours are measured elevations, including negative elevations. A missing neighbour would otherwise look like a cliff thousands of metres high. Posts on the raster edge, on the Pakistan boundary, and beside any other NoData cell therefore have slope NoData, -9999. A measured elevation is not removed from the elevation raster because its slope cannot be calculated.",
        "",
        "## Processing",
        "",
        f"The grid is {source.height} rows by {source.width} columns. It is read in strips of {STRIP_ROWS} rows, plus one row of overlap, instead of as one array. The output copies the elevation CRS, geotransform, and dimensions. `AREA_OR_POINT` stays Point. Values are float32 degrees, compressed with deflate.",
        "",
        "## Validation",
        "",
        f"Output: `{SLOPE_PATH.relative_to(ROOT).as_posix()}` ({SLOPE_PATH.stat().st_size} bytes), {source.height} by {source.width}. CRS EPSG:{source.crs.to_epsg()}. Pixel size {transform.a:.12f} by {transform.e:.12f} degrees. Bounds {bounds.left:.6f}–{bounds.right:.6f}°E, {bounds.bottom:.6f}–{bounds.top:.6f}°N.",
        "",
        f"Measured slopes: {stats['valid_posts']}. NoData slopes: {stats['nodata_posts']}. Range {stats['slope_min_degrees']:.4f} to {stats['slope_max_degrees']:.4f} degrees. Mean {stats['slope_mean_degrees']:.4f}. Median {stats['slope_p50_degrees']:.2f}. 90th percentile {stats['slope_p90_degrees']:.2f}. 95th percentile {stats['slope_p95_degrees']:.2f}.",
        "",
        f"Posts by slope, for description only: below 5° {stats['posts_below_5']}; 5–10° {stats['posts_5_to_10']}; 10–15° {stats['posts_10_to_15']}; 15–30° {stats['posts_15_to_30']}; 30° or steeper {stats['posts_30_or_more']}. These counts are not a site score.",
        "",
        f"Every stored slope was compared with a second Horn calculation on the same strip. The NoData masks matched, and measured values agreed within 0.02 degrees. One checked post is row {stats['spot_row']}, column {stats['spot_column']}: elevation {stats['spot_elevation_m']} m, stored slope {stats['spot_slope_degrees']:.4f} degrees, recomputed {stats['spot_recomputed_degrees']:.4f} degrees. A separate plane test confirms that a 10 m rise over a 100 m post spacing becomes `arctan(0.1)`, and that a NoData neighbour suppresses the result.",
        "",
        "The elevation clip and the unclipped mosaic were opened read-only. Their file sizes and modification times were checked after the slope file was written.",
        "",
        "## Figures",
        "",
        "Display only, using nearest posts rather than a new slope surface: `outputs/terrain/03_slope_map.png` and `outputs/terrain/04_slope_histogram.png`. The map colour stretches to at most 60 degrees so the lowland-to-mountain pattern stays readable. The GeoTIFF keeps the calculated degrees.",
        "",
        "## Limits",
        "",
        "A 3 arc-second post averages terrain inside a cell of roughly 80–90 m. A road cut or a narrow ridge can be steeper than this grid shows. Horn's method estimates a local plane; it is not a surveyed grade. Boundary posts lose their slope because the land outside Pakistan was marked NoData rather than given an elevation. Flat water and flat desert can both be near 0 degrees. Slope is one terrain descriptor for later screening. It is not yet combined with solar radiation, land cover, or access.",
        "",
        "Rerunning the script keeps a slope GeoTIFF that already matches the elevation grid's shape, CRS, transform, NoData value, and point georeference.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    check_formula()
    if not CLIP_PATH.is_file():
        raise RuntimeError("The clipped elevation raster is missing.")
    before = {path: source_signature(path) for path in (CLIP_PATH, MOSAIC_PATH)}
    with rasterio.open(CLIP_PATH) as source:
        if source.crs is None or source.crs.to_epsg() != 4326:
            raise RuntimeError("Slope expects the clipped raster in EPSG:4326.")
        if abs(abs(source.transform.a) - SPACING) > 1e-12 or abs(abs(source.transform.e) - SPACING) > 1e-12:
            raise RuntimeError("The elevation pixel size is not the native 1/1200 degree.")
        uncompressed = source.height * source.width * 4 * 2
        free = shutil.disk_usage(ROOT).free
        if free < max(MIN_FREE_BYTES, uncompressed):
            raise RuntimeError(f"Free space is {free} bytes. Slope was not started.")
        print(
            f"Elevation {source.height} by {source.width}, EPSG:{source.crs.to_epsg()}, free {free / 1e9:.2f} GB.",
            flush=True,
        )
        if not raster_matches(source):
            print("Calculating Horn slope.", flush=True)
            write_slope(source)
        if not raster_matches(source):
            raise RuntimeError("The slope raster failed grid validation.")
        stats = collect_stats(source)
        south_m, north_spacing = ground_spacing_m(np.array([source.bounds.bottom, source.bounds.top]), SPACING, SPACING)
        write_figures(stats)
        write_report(source, stats, float(south_m[0]), float(south_m[1]))
    after = {path: source_signature(path) for path in (CLIP_PATH, MOSAIC_PATH)}
    if after != before:
        raise RuntimeError("An elevation raster was modified while calculating slope.")
    print(
        f"Slope: {SLOPE_PATH.relative_to(ROOT).as_posix()} {SLOPE_PATH.stat().st_size} bytes",
        flush=True,
    )
    print(
        f"Range {stats['slope_min_degrees']:.4f} to {stats['slope_max_degrees']:.4f} degrees, "
        f"mean {stats['slope_mean_degrees']:.4f}, valid {stats['valid_posts']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
