"""Pakistan land-cover counts from the 20 validated WorldCover 2021 v200 Map tiles.

This step does not download, mosaic, resample, or reclassify. Each COG is
opened read-only and walked with Rasterio block windows. A block whose
rectangle misses the Pakistan ADM0 polygon is not read. A block that the
polygon crosses gets a mask of that window only, built from that window's
transform. Pixel centres decide inclusion. NoData 0 is counted apart from
the legend classes.

Area is not 100 square metres per pixel. Each latitude row has one cached
weight: the product of the WGS84 east-west and north-south ground lengths of
a 1/12000-degree pixel, evaluated at that row's pixel-centre latitude. The
lengths use the same radii as ``srtm_slope.ground_spacing_m``.

    .venv\\Scripts\\python.exe src\\solar_site\\worldcover_class_stats.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.windows import bounds as window_bounds
from rasterio.windows import transform as window_transform

from collect_nasa_power_monthly import boundary_bbox, load_polygons, polygon_contains
from srtm_slope import ground_spacing_m


ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0.geojson"
METADATA_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0_metadata.json"
INVENTORY_PATH = ROOT / "data" / "processed" / "worldcover" / "worldcover_download_inventory.csv"
CSV_PATH = ROOT / "data" / "processed" / "worldcover" / "worldcover_class_area.csv"
REPORT_PATH = ROOT / "docs" / "WORLDCOVER_CLASS_AREA_REPORT.md"

SPACING = 1.0 / 12000.0
MAX_WINDOW_PIXELS = 1024 * 1024
MAX_SUBSET_BYTES = 64 * 1024 * 1024
BIN_DEGREES = 0.25

CLASS_NAMES = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}
CLASS_CODES = tuple(CLASS_NAMES)
NODATA = 0
NCLASS = 1 + len(CLASS_CODES)
CLASS_LUT = np.full(256, 255, dtype=np.uint8)
CLASS_LUT[NODATA] = 0
for _index, _code in enumerate(CLASS_CODES, start=1):
    CLASS_LUT[_code] = _index


class LatitudeIndex:
    """Even-odd crossings of the ADM0 rings, cached by pixel-centre latitude.

    The ray is cast east. A centre is inside when the number of boundary
    longitudes strictly east of it is odd. Horizontal edges do not cross a
    latitude, matching ``polygon_contains``. A centre that lands exactly on
    a non-horizontal edge is counted only when that same ray test says so:
    the western side of a vertical edge counts, and the eastern side does not.
    Rings are straight chords in longitude and latitude, not geodesic edges.
    """

    def __init__(self, polygons: list) -> None:
        lat0: list[float] = []
        lat1: list[float] = []
        lon0: list[float] = []
        lon1: list[float] = []
        h_lat: list[float] = []
        h_lon0: list[float] = []
        h_lon1: list[float] = []
        for rings in polygons:
            for ring in rings:
                count = len(ring)
                for index in range(count):
                    x1, y1 = ring[index]
                    x2, y2 = ring[(index + 1) % count]
                    if x1 == x2 and y1 == y2:
                        continue
                    if y1 == y2:
                        h_lat.append(y1)
                        h_lon0.append(min(x1, x2))
                        h_lon1.append(max(x1, x2))
                        continue
                    if y1 < y2:
                        lat0.append(y1)
                        lat1.append(y2)
                        lon0.append(x1)
                        lon1.append(x2)
                    else:
                        lat0.append(y2)
                        lat1.append(y1)
                        lon0.append(x2)
                        lon1.append(x1)
        self.lat0 = np.asarray(lat0, dtype=np.float64)
        self.lat1 = np.asarray(lat1, dtype=np.float64)
        self.lon0 = np.asarray(lon0, dtype=np.float64)
        self.lon1 = np.asarray(lon1, dtype=np.float64)
        self.h_lat = np.asarray(h_lat, dtype=np.float64)
        self.h_lon0 = np.asarray(h_lon0, dtype=np.float64)
        self.h_lon1 = np.asarray(h_lon1, dtype=np.float64)
        self._bins: dict[int, np.ndarray] = {}
        grouped: dict[int, list[int]] = {}
        for index, (lower, upper) in enumerate(zip(self.lat0, self.lat1)):
            first = int(math.floor(lower / BIN_DEGREES))
            last = int(math.floor((upper - 1e-15) / BIN_DEGREES))
            for key in range(first, last + 1):
                grouped.setdefault(key, []).append(index)
        self._bins = {key: np.asarray(values, dtype=np.int32) for key, values in grouped.items()}
        self._h_bins: dict[int, np.ndarray] = {}
        h_grouped: dict[int, list[int]] = {}
        for index, latitude in enumerate(self.h_lat):
            h_grouped.setdefault(int(math.floor(latitude / BIN_DEGREES)), []).append(index)
        self._h_bins = {key: np.asarray(values, dtype=np.int32) for key, values in h_grouped.items()}
        self._crossings: dict[int, np.ndarray] = {}
        self._areas: dict[int, float] = {}

    def latitude_key(self, latitude: float) -> int:
        return int(math.floor(latitude / SPACING + 1e-8))

    def crossings(self, latitude: float) -> np.ndarray:
        key = self.latitude_key(latitude)
        cached = self._crossings.get(key)
        if cached is not None:
            return cached
        indexes = self._bins.get(int(math.floor(latitude / BIN_DEGREES)))
        if indexes is None or indexes.size == 0:
            found = np.empty(0, dtype=np.float64)
        else:
            lower = self.lat0[indexes]
            upper = self.lat1[indexes]
            selected = indexes[(lower <= latitude) & (latitude < upper)]
            if selected.size == 0:
                found = np.empty(0, dtype=np.float64)
            else:
                span = self.lat1[selected] - self.lat0[selected]
                fraction = (latitude - self.lat0[selected]) / span
                found = np.sort(self.lon0[selected] + fraction * (self.lon1[selected] - self.lon0[selected]))
        self._crossings[key] = found
        return found

    def contains(self, longitude: float, latitude: float) -> bool:
        found = self.crossings(latitude)
        east = found.size - int(np.searchsorted(found, longitude, side="right"))
        return bool(east & 1)

    def edges_touch(self, west: float, south: float, east: float, north: float) -> bool:
        first = int(math.floor(south / BIN_DEGREES))
        last = int(math.floor((north - 1e-15) / BIN_DEGREES))
        for key in range(first, last + 1):
            indexes = self._bins.get(key)
            if indexes is not None and indexes.size:
                lon_lo = np.minimum(self.lon0[indexes], self.lon1[indexes])
                lon_hi = np.maximum(self.lon0[indexes], self.lon1[indexes])
                hit = (
                    (self.lat1[indexes] >= south)
                    & (self.lat0[indexes] <= north)
                    & (lon_hi >= west)
                    & (lon_lo <= east)
                )
                if bool(np.any(hit)):
                    return True
            horizontal = self._h_bins.get(key)
            if horizontal is not None and horizontal.size:
                hit_h = (
                    (self.h_lat[horizontal] >= south)
                    & (self.h_lat[horizontal] <= north)
                    & (self.h_lon1[horizontal] >= west)
                    & (self.h_lon0[horizontal] <= east)
                )
                if bool(np.any(hit_h)):
                    return True
        return False

    def pixel_area_m2(self, latitude: float) -> float:
        key = self.latitude_key(latitude)
        cached = self._areas.get(key)
        if cached is not None:
            return cached
        east, north = ground_spacing_m(np.asarray([latitude], dtype=np.float64), SPACING, SPACING)
        area = float(east[0] * north[0])
        if not math.isfinite(area) or area <= 0.0 or area == 100.0:
            raise RuntimeError(f"Refusing pixel area {area} at latitude {latitude}.")
        self._areas[key] = area
        return area


class ClassStats:
    def __init__(self) -> None:
        self.pixels = np.zeros(NCLASS, dtype=np.int64)
        self.area_m2 = np.zeros(NCLASS, dtype=np.float64)
        self.blocks_read = 0
        self.blocks_skipped = 0
        self.boundary_blocks = 0

    def add_block(self, values: np.ndarray, inside: np.ndarray | None, areas: np.ndarray) -> None:
        if values.ndim != 2 or values.shape[0] != areas.shape[0]:
            raise RuntimeError("The class block does not match its latitude weights.")
        if values.size > MAX_WINDOW_PIXELS:
            raise RuntimeError("A window exceeded one native 1024 by 1024 block.")
        mapped = CLASS_LUT[values]
        if inside is None:
            if bool(np.any(mapped == 255)):
                raise RuntimeError(f"Unexpected class code {int(values[mapped == 255][0])}.")
            rows = np.arange(values.shape[0], dtype=np.int32)[:, None]
            index = rows * NCLASS + mapped.astype(np.int32)
            counts = np.bincount(index.ravel(), minlength=values.shape[0] * NCLASS)
        else:
            if inside.shape != values.shape:
                raise RuntimeError("The boundary mask does not match the window.")
            selected = inside
            if bool(np.any(mapped[selected] == 255)):
                raise RuntimeError(f"Unexpected class code {int(values[selected][mapped[selected] == 255][0])}.")
            if not bool(np.any(selected)):
                return
            rows = np.broadcast_to(np.arange(values.shape[0], dtype=np.int32)[:, None], values.shape)
            index = rows[selected] * NCLASS + mapped[selected].astype(np.int32)
            counts = np.bincount(index, minlength=values.shape[0] * NCLASS)
        table = counts.reshape(values.shape[0], NCLASS)
        self.pixels += table.sum(axis=0)
        self.area_m2 += table.T @ areas


def load_inventory() -> list[dict[str, str]]:
    with INVENTORY_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 20:
        raise RuntimeError(f"The validated inventory has {len(rows)} rows, not 20.")
    for row in rows:
        if row["validation_status"] != "passed":
            raise RuntimeError(f"{row['tile_id']} is not a passed Map tile.")
        path = ROOT / row["local_path"]
        size = path.stat().st_size
        if size != int(row["file_size_bytes"]) or size != int(row["expected_bytes"]):
            raise RuntimeError(f"{row['tile_id']} size does not match the validated inventory.")
        if not row["local_path"].endswith("_Map.tif"):
            raise RuntimeError(f"{row['tile_id']} is not a Map file.")
    return rows


def source_fingerprint(rows: list[dict[str, str]]) -> list[tuple[str, int]]:
    fingerprint = []
    for row in rows:
        path = ROOT / row["local_path"]
        fingerprint.append((row["local_path"], path.stat().st_size))
    fingerprint.append((INVENTORY_PATH.relative_to(ROOT).as_posix(), INVENTORY_PATH.stat().st_size))
    return fingerprint


def assert_sources_unchanged(before: list[tuple[str, int]]) -> None:
    rows = load_inventory()
    after = source_fingerprint(rows)
    if after != before:
        raise RuntimeError("A source Map file or the download inventory changed size during the count.")


def row_latitudes(transform: rasterio.Affine, row_off: int, height: int) -> np.ndarray:
    rows = np.arange(row_off, row_off + height, dtype=np.float64)
    return transform.f + (rows + 0.5) * transform.e


def row_areas(index: LatitudeIndex, latitudes: np.ndarray) -> np.ndarray:
    return np.asarray([index.pixel_area_m2(float(latitude)) for latitude in latitudes], dtype=np.float64)


def centre_mask(index: LatitudeIndex, transform: rasterio.Affine, height: int, width: int) -> np.ndarray:
    """Pixel-centre mask for one window. ``transform`` is that window's transform."""
    mask = np.zeros((height, width), dtype=bool)
    columns = np.arange(width, dtype=np.float64)
    longitudes = transform.c + (columns + 0.5) * transform.a
    for row in range(height):
        latitude = float(transform.f + (row + 0.5) * transform.e)
        found = index.crossings(latitude)
        east = found.size - np.searchsorted(found, longitudes, side="right")
        mask[row] = (east & 1) == 1
    return mask


def classify_window(index: LatitudeIndex, dataset, window: Window, bbox: dict[str, float]) -> str:
    west, south, east, north = window_bounds(window, dataset.transform)
    if (
        east < bbox["longitude_min"]
        or west > bbox["longitude_max"]
        or north < bbox["latitude_min"]
        or south > bbox["latitude_max"]
    ):
        return "outside"
    if index.edges_touch(west, south, east, north):
        return "boundary"
    transform = window_transform(window, dataset.transform)
    longitude = float(transform.c + (window.width / 2.0) * transform.a)
    latitude = float(transform.f + (window.height / 2.0) * transform.e)
    return "inside" if index.contains(longitude, latitude) else "outside"


def read_window(dataset, window: Window, tile_id: str) -> np.ndarray:
    if window.width * window.height > MAX_WINDOW_PIXELS:
        raise RuntimeError(f"{tile_id} produced a window larger than one native block.")
    try:
        values = dataset.read(1, window=window)
    except Exception as exc:
        raise RuntimeError(f"Unreadable data in {tile_id} at window {window}.") from exc
    if values.shape != (int(window.height), int(window.width)):
        raise RuntimeError(f"Unreadable data in {tile_id}: window shape {values.shape}.")
    return values


def consume_window(index: LatitudeIndex, dataset, window: Window, kind: str, stats: ClassStats) -> np.ndarray | None:
    values = read_window(dataset, window, dataset.name)
    latitudes = row_latitudes(dataset.transform, int(window.row_off), int(window.height))
    areas = row_areas(index, latitudes)
    mask = None
    if kind == "boundary":
        mask = centre_mask(index, window_transform(window, dataset.transform), int(window.height), int(window.width))
        stats.boundary_blocks += 1
    elif kind != "inside":
        raise RuntimeError(f"Unexpected window kind {kind}.")
    stats.add_block(values, mask, areas)
    stats.blocks_read += 1
    return mask


def check_dataset(dataset, row: dict[str, str]) -> None:
    if dataset.width != 36000 or dataset.height != 36000 or dataset.count != 1:
        raise RuntimeError(f"{row['tile_id']} is not a 36000 by 36000 one-band Map.")
    if dataset.dtypes[0] != "uint8" or dataset.nodata != 0:
        raise RuntimeError(f"{row['tile_id']} is not uint8 with NoData 0.")
    if dataset.crs is None or dataset.crs.to_epsg() != 4326:
        raise RuntimeError(f"{row['tile_id']} is not EPSG:4326.")
    if abs(dataset.res[0] - SPACING) > 1e-12 or abs(dataset.res[1] - SPACING) > 1e-12:
        raise RuntimeError(f"{row['tile_id']} is not on the native 1/12000-degree grid.")
    if dataset.transform.a <= 0 or dataset.transform.e >= 0:
        raise RuntimeError(f"{row['tile_id']} is not a north-up geographic grid.")


def accumulate(rows: list[dict[str, str]], index: LatitudeIndex, bbox: dict[str, float], stats: ClassStats) -> None:
    for row in rows:
        path = ROOT / row["local_path"]
        with rasterio.open(path) as dataset:
            check_dataset(dataset, row)
            for _, window in dataset.block_windows(1):
                kind = classify_window(index, dataset, window, bbox)
                if kind == "outside":
                    stats.blocks_skipped += 1
                    continue
                consume_window(index, dataset, window, kind, stats)
                if stats.blocks_read % 200 == 0:
                    print(f"{row['tile_id']}: {stats.blocks_read} blocks read", flush=True)
        print(
            f"{row['tile_id']}: read {stats.blocks_read} blocks, skipped {stats.blocks_skipped}, "
            f"boundary blocks {stats.boundary_blocks}",
            flush=True,
        )


def sample_agreement(index: LatitudeIndex, polygons, dataset, window: Window, mask: np.ndarray) -> int:
    transform = window_transform(window, dataset.transform)
    checked = 0
    for row in range(0, int(window.height), 64):
        for column in range(0, int(window.width), 64):
            longitude = float(transform.c + (column + 0.5) * transform.a)
            latitude = float(transform.f + (row + 0.5) * transform.e)
            ray = index.contains(longitude, latitude)
            reference = polygon_contains(polygons, longitude, latitude)
            if ray != reference or ray != bool(mask[row, column]):
                raise RuntimeError(
                    f"Pixel-centre test disagreed at longitude {longitude}, latitude {latitude}."
                )
            checked += 1
    return checked


def validate_subset(rows: list[dict[str, str]], polygons, index: LatitudeIndex, bbox: dict[str, float]) -> dict:
    south_area = index.pixel_area_m2(24.0 + 0.5 * SPACING)
    north_area = index.pixel_area_m2(36.0 + 0.5 * SPACING)
    if not (north_area < south_area):
        raise RuntimeError("Pixel area did not decrease toward the north.")
    square = [[(60.0, 24.0), (61.0, 24.0), (61.0, 25.0), (60.0, 25.0), (60.0, 24.0)]]
    probe = LatitudeIndex([square])
    if not probe.contains(60.5, 24.5) or probe.contains(61.5, 24.5):
        raise RuntimeError("The synthetic pixel-centre test failed.")
    if probe.contains(60.5, 24.5) != polygon_contains([square], 60.5, 24.5):
        raise RuntimeError("The ray test does not match polygon_contains.")

    tile = next(row for row in rows if row["tile_id"] == "N27E066")
    coast = next(row for row in rows if row["tile_id"] == "N21E066")
    found: dict[str, tuple[dict[str, str], Window, str]] = {}
    for row in (tile, coast):
        with rasterio.open(ROOT / row["local_path"]) as dataset:
            check_dataset(dataset, row)
            for _, window in dataset.block_windows(1):
                kind = classify_window(index, dataset, window, bbox)
                if kind in ("inside", "boundary") and kind not in found:
                    found[kind] = (row, window, kind)
                if "inside" in found and "boundary" in found:
                    break
        if "inside" in found and "boundary" in found:
            break
    if "inside" not in found or "boundary" not in found:
        raise RuntimeError("The subset did not find both an interior block and a boundary block.")

    tracemalloc.start()
    details = []
    checked = 0
    for kind in ("inside", "boundary"):
        row, window, label = found[kind]
        stats = ClassStats()
        with rasterio.open(ROOT / row["local_path"]) as dataset:
            mask = consume_window(index, dataset, window, label, stats)
            if label == "boundary":
                checked = sample_agreement(index, polygons, dataset, window, mask)
                if mask.shape != (int(window.height), int(window.width)):
                    raise RuntimeError("The boundary mask escaped the current window.")
        total = int(stats.pixels.sum())
        if total <= 0 or int(stats.pixels[0]) + int(stats.pixels[1:].sum()) != total:
            raise RuntimeError("Class counts and NoData do not add up to the included pixels.")
        if float(stats.area_m2.sum()) <= 0.0:
            raise RuntimeError("The subset produced no area.")
        details.append(
            {
                "tile_id": row["tile_id"],
                "kind": label,
                "row_off": int(window.row_off),
                "col_off": int(window.col_off),
                "height": int(window.height),
                "width": int(window.width),
                "pixels": total,
                "nodata_pixels": int(stats.pixels[0]),
                "codes": [CLASS_CODES[i] for i in range(len(CLASS_CODES)) if stats.pixels[i + 1] > 0],
            }
        )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if peak > MAX_SUBSET_BYTES:
        raise RuntimeError(f"Subset peak memory was {peak} bytes, above the one-window budget.")
    return {
        "south_area_m2": south_area,
        "north_area_m2": north_area,
        "checked_centres": checked,
        "peak_bytes": peak,
        "windows": details,
        "parts": len(polygons),
        "holes": sum(max(0, len(rings) - 1) for rings in polygons),
    }


def write_csv(stats: ClassStats) -> float:
    valid_area = float(stats.area_m2[1:].sum())
    if valid_area <= 0.0:
        raise RuntimeError("There is no valid land-cover area to use as the denominator.")
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = CSV_PATH.with_suffix(".csv.partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_code", "class_name", "pixel_count", "estimated_area_km2", "percent_valid_area"])
        for offset, code in enumerate(CLASS_CODES, start=1):
            area_km2 = float(stats.area_m2[offset]) / 1_000_000.0
            percent = 100.0 * float(stats.area_m2[offset]) / valid_area
            writer.writerow([code, CLASS_NAMES[code], int(stats.pixels[offset]), f"{area_km2:.8f}", f"{percent:.6f}"])
        nodata_km2 = float(stats.area_m2[0]) / 1_000_000.0
        writer.writerow([NODATA, "NoData", int(stats.pixels[0]), f"{nodata_km2:.8f}", ""])
    temporary.replace(CSV_PATH)
    return valid_area


def write_report(stats: ClassStats, subset: dict, valid_area_m2: float, metadata: dict, bbox: dict) -> None:
    valid_pixels = int(stats.pixels[1:].sum())
    nodata_pixels = int(stats.pixels[0])
    included = valid_pixels + nodata_pixels
    lines = [
        "# WorldCover class area",
        "",
        "This is a count of the 20 validated ESA WorldCover 10 m 2021 v200 Map tiles inside the Pakistan ADM0 outline. The source COGs were opened read-only. They were not resampled, mosaicked, clipped to a new raster, or reclassified. National raster export and maps are a later step with their own disk budget.",
        "",
        "Attribution: (c) ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. Citation: Zanaga, D., et al. (2022). ESA WorldCover 10 m 2021 v200. https://doi.org/10.5281/zenodo.7254221. Licence: CC BY 4.0.",
        "",
        "## Boundary rule",
        "",
        f"The outline is `{BOUNDARY_PATH.relative_to(ROOT).as_posix()}`, geoBoundaries Pakistan ADM0, boundary ID {metadata.get('boundaryID', '')}, year {metadata.get('boundaryYearRepresented', '')}, licence {metadata.get('boundaryLicense', '')}. The loaded geometry has {subset['parts']} polygon parts, {subset['holes']} holes, and {bbox['vertex_count']} vertices. Bounds are longitude {bbox['longitude_min']:.6f} to {bbox['longitude_max']:.6f} and latitude {bbox['latitude_min']:.6f} to {bbox['latitude_max']:.6f}.",
        "",
        "A pixel is included only when its centre is inside that polygon. The test is the same even-odd east ray already used for NASA POWER cell centres: count boundary crossings strictly east of the centre, and keep the centre when that count is odd. Edges are the straight longitude-latitude chords of the GeoJSON rings, not geodesic curves. Horizontal edges do not create a crossing. A centre that sits exactly on a vertical edge follows that ray, so the western side is included and the eastern side is excluded. A hole ring is included in the same ray, so a centre inside a hole has an even count and is excluded.",
        "",
        "Rasterio `block_windows(1)` supplies each native 1024 by 1024 tile, including the smaller edge blocks. A block whose outer rectangle misses the ADM0 bounding box is skipped and is not read. If no ring edge meets the block rectangle, one centre classifies the whole block as inside or outside. If an edge meets the rectangle, the script builds a Boolean mask of that window only, using that window's transform, and discards it after the block is counted. No national mask is allocated. A window larger than 1024 by 1024 is refused.",
        "",
        "Adjacent 3-degree tiles meet on a pixel edge. A tile of 36,000 pixels at 1/12000 degree places centres half a pixel inside its footprint, so the next tile starts on the next centre. Centres are not shared and there is no empty centre between tiles. The 16 squares with zero polygon intersection were not part of this count.",
        "",
        "## Area method",
        "",
        "Each included pixel keeps its original class code and its native grid. Its area is the product of two WGS84 arc lengths at the pixel-centre latitude: east-west length is the prime-vertical radius times the cosine of latitude times 1/12000 degree in radians, and north-south length is the meridional radius times the same angle. The radii are the ones in `srtm_slope.ground_spacing_m` (semi-major axis 6378137 m, flattening 1/298.257223563). Weights are cached by latitude row, so every pixel on one row shares one weight. This is a local rectangular approximation of the geographic pixel. It is not a geodesic polygon of the pixel, and it is not 100 square metres.",
        "",
        f"The cached weight is {subset['south_area_m2']:.4f} square metres at latitude 24 degrees plus half a pixel, the row of centres just north of 24N, and {subset['north_area_m2']:.4f} square metres at latitude 36 degrees plus half a pixel. The northern pixel is smaller because a degree of longitude is shorter there.",
        "",
        "## Denominator",
        "",
        "`percent_valid_area` is 100 times that class's estimated area divided by the estimated area of every included pixel whose code is a legend class. NoData 0 is excluded from the denominator and from the class totals. Pixels outside the ADM0 outline are excluded from both. The NoData row in the CSV has a blank percentage for that reason.",
        "",
        f"Included pixel centres: {included}. Valid class pixels: {valid_pixels}. NoData pixels inside the outline: {nodata_pixels}. Valid area, the denominator: {valid_area_m2 / 1_000_000.0:.4f} km2. NoData area inside the outline: {float(stats.area_m2[0]) / 1_000_000.0:.4f} km2. Included area, valid plus NoData: {float(stats.area_m2.sum()) / 1_000_000.0:.4f} km2.",
        "",
        "The geoBoundaries metadata quotes a polygon area of "
        f"{float(metadata.get('meanAreaSqKM', 'nan')):.4f} km2. That figure uses the publisher's own area method. This count uses pixel centres and the WGS84 rectangle above, so the two numbers are not required to match. The comparison is only a scale check.",
        "",
        "## Subset validation",
        "",
        f"Before the national count, the script checked a one-degree synthetic square, the northward decrease in pixel area, and two real blocks. The boundary block was compared with `polygon_contains` at {subset['checked_centres']} pixel centres. Peak traced memory during those two blocks was {subset['peak_bytes']} bytes, under the 64 MB guard. Class codes outside the legend stop the run. An unreadable window stops the run before the CSV is written.",
        "",
    ]
    for window in subset["windows"]:
        lines.append(
            f"- {window['tile_id']} {window['kind']} block at row {window['row_off']}, column {window['col_off']}, "
            f"shape {window['height']} by {window['width']}: {window['pixels']} included pixels, "
            f"{window['nodata_pixels']} NoData, class codes present {window['codes']}."
        )
    lines.extend(
        [
            "",
            "## Result",
            "",
            f"Blocks read: {stats.blocks_read}. Blocks skipped: {stats.blocks_skipped}. Boundary blocks, the only ones with an explicit mask: {stats.boundary_blocks}.",
            "",
            "| Code | Class | Pixels | Area km2 | Percent of valid area |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for offset, code in enumerate(CLASS_CODES, start=1):
        area_km2 = float(stats.area_m2[offset]) / 1_000_000.0
        percent = 100.0 * float(stats.area_m2[offset]) / valid_area_m2
        lines.append(
            f"| {code} | {CLASS_NAMES[code]} | {int(stats.pixels[offset])} | {area_km2:.4f} | {percent:.4f} |"
        )
    lines.extend(
        [
            "",
            f"NoData 0 inside the outline: {nodata_pixels} pixels, {float(stats.area_m2[0]) / 1_000_000.0:.4f} km2. It is reported in the CSV and is not a land-cover class.",
            "",
            "## Missing coverage",
            "",
            "The acquisition inventory already showed that the 20 Map tiles account for the ADM0 polygon area and that the other 16 candidate squares contribute none. This count therefore has no missing tile inside the outline. Missing Map information, if any, is the NoData area above: those centres are inside Pakistan and inside a Map tile, but the pixel value is 0. They are not assigned to bare or sparse vegetation.",
            "",
            "Land outside Pakistan that happens to lie in a tile is not missing coverage. Those blocks were skipped or masked out. The InputQuality layer was not used. This table is not a suitability score.",
            "",
            f"CSV: `{CSV_PATH.relative_to(ROOT).as_posix()}`.",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = load_inventory()
    before = source_fingerprint(rows)
    polygons, properties = load_polygons(BOUNDARY_PATH)
    bbox = boundary_bbox(polygons)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    print(
        f"Boundary {metadata.get('boundaryID')} vertices {bbox['vertex_count']}. "
        f"Feature {properties.get('shapeName', '')}.",
        flush=True,
    )
    index = LatitudeIndex(polygons)
    subset = validate_subset(rows, polygons, index, bbox)
    print(
        f"Subset passed. Peak memory {subset['peak_bytes']} bytes. "
        f"Pixel area {subset['south_area_m2']:.4f} m2 at 24N and {subset['north_area_m2']:.4f} m2 at 36N.",
        flush=True,
    )
    stats = ClassStats()
    accumulate(rows, index, bbox, stats)
    valid_area = write_csv(stats)
    write_report(stats, subset, valid_area, metadata, bbox)
    assert_sources_unchanged(before)
    print(
        f"Valid pixels {int(stats.pixels[1:].sum())}. NoData pixels {int(stats.pixels[0])}. "
        f"Valid area km2 {valid_area / 1_000_000.0:.4f}.",
        flush=True,
    )
    print(f"Wrote {CSV_PATH.relative_to(ROOT).as_posix()}", flush=True)
    print(f"Wrote {REPORT_PATH.relative_to(ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        raise
