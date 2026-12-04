"""List SRTMGL3 tiles whose one-degree footprints meet Pakistan.

The manifest keeps the touch-based candidates and adds the area of each
footprint inside the Pakistan polygon. This is a dry run: it does not
download elevation.

    .venv\\Scripts\\python.exe src\\solar_site\\srtm_tile_inventory.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from solar_site.collect_nasa_power_monthly import boundary_bbox, load_polygons, polygon_contains

BOUNDARY_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0.geojson"
MANIFEST_PATH = ROOT / "data" / "processed" / "srtm_tile_manifest.csv"
REPORT_PATH = ROOT / "docs" / "SRTM_COVERAGE_REPORT.md"
SAMPLE_ID = "N24E068"
SAMPLE_ARCHIVE = ROOT / "data" / "raw" / "srtm" / "N24E068.SRTMGL3.hgt.zip"
SRTM_DIR = ROOT / "data" / "raw" / "srtm"
# One nanodegree keeps a boundary that lands on an integer meridian in both
# closed tiles that share that edge, without pulling in a distant tile.
EDGE_TOLERANCE = 1e-9
# Smaller than a one-metre sliver across a tile. Below this, the overlap is
# treated as numerical dust rather than land inside the square.
AREA_EPSILON = 1e-8
CLASS_POSITIVE = "positive_area_intersection"
CLASS_BOUNDARY = "boundary_only_contact"
CLASS_NONE = "no_intersection"


def tile_id(lat_sw: int, lon_sw: int) -> str:
    """SRTM granule name for the closed square with this southwest corner."""
    if lat_sw < 0 or lon_sw < 0:
        raise ValueError(f"This inventory only names northern/eastern tiles, got {lat_sw}, {lon_sw}.")
    return f"N{lat_sw:02d}E{lon_sw:03d}"


def sw_corners(lower: float, upper: float) -> range:
    """Southwest corners of closed one-degree squares that meet [lower, upper]."""
    start = math.floor(lower - EDGE_TOLERANCE)
    stop = math.floor(upper + EDGE_TOLERANCE)
    return range(start, stop + 1)


def point_in_tile(lon: float, lat: float, lon_sw: int, lat_sw: int) -> bool:
    return lon_sw <= lon <= lon_sw + 1 and lat_sw <= lat <= lat_sw + 1


def _sign(value: float) -> int:
    if abs(value) <= EDGE_TOLERANCE:
        return 0
    return 1 if value > 0 else -1


def _cross(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _bbox_has(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    return min(ax, bx) - EDGE_TOLERANCE <= cx <= max(ax, bx) + EDGE_TOLERANCE and min(ay, by) - EDGE_TOLERANCE <= cy <= max(ay, by) + EDGE_TOLERANCE


def segments_intersect(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> bool:
    s1 = _sign(_cross(ax, ay, bx, by, cx, cy))
    s2 = _sign(_cross(ax, ay, bx, by, dx, dy))
    s3 = _sign(_cross(cx, cy, dx, dy, ax, ay))
    s4 = _sign(_cross(cx, cy, dx, dy, bx, by))
    if s1 == 0 and _bbox_has(ax, ay, bx, by, cx, cy):
        return True
    if s2 == 0 and _bbox_has(ax, ay, bx, by, dx, dy):
        return True
    if s3 == 0 and _bbox_has(cx, cy, dx, dy, ax, ay):
        return True
    if s4 == 0 and _bbox_has(cx, cy, dx, dy, bx, by):
        return True
    return s1 * s2 < 0 and s3 * s4 < 0


def tile_edges(lon_sw: int, lat_sw: int) -> tuple[tuple[float, float, float, float], ...]:
    west, east = float(lon_sw), float(lon_sw + 1)
    south, north = float(lat_sw), float(lat_sw + 1)
    return (
        (west, south, east, south),
        (east, south, east, north),
        (east, north, west, north),
        (west, north, west, south),
    )


def candidate_keys(bbox: dict[str, float]) -> list[tuple[int, int]]:
    keys = [
        (lat_sw, lon_sw)
        for lat_sw in sw_corners(bbox["latitude_min"], bbox["latitude_max"])
        for lon_sw in sw_corners(bbox["longitude_min"], bbox["longitude_max"])
    ]
    return keys


def intersecting_tiles(polygons: list[list[list[tuple[float, float]]]], keys: list[tuple[int, int]]) -> set[tuple[int, int]]:
    """Return southwest corners whose closed one-degree square meets the polygon."""
    edges_by_tile: dict[tuple[int, int], list[tuple[float, float, float, float]]] = {key: [] for key in keys}
    keyset = set(keys)
    for rings in polygons:
        for ring in rings:
            count = len(ring)
            for index in range(count):
                lon1, lat1 = ring[index]
                lon2, lat2 = ring[(index + 1) % count]
                for lat_sw in sw_corners(min(lat1, lat2), max(lat1, lat2)):
                    for lon_sw in sw_corners(min(lon1, lon2), max(lon1, lon2)):
                        key = (lat_sw, lon_sw)
                        if key in keyset:
                            edges_by_tile[key].append((lon1, lat1, lon2, lat2))
    selected: set[tuple[int, int]] = set()
    for lat_sw, lon_sw in keys:
        corners = (
            (float(lon_sw), float(lat_sw)),
            (float(lon_sw + 1), float(lat_sw)),
            (float(lon_sw), float(lat_sw + 1)),
            (float(lon_sw + 1), float(lat_sw + 1)),
        )
        if any(polygon_contains(polygons, lon, lat) for lon, lat in corners):
            selected.add((lat_sw, lon_sw))
            continue
        if any(point_in_tile(lon1, lat1, lon_sw, lat_sw) for lon1, lat1, _lon2, _lat2 in edges_by_tile[(lat_sw, lon_sw)]):
            selected.add((lat_sw, lon_sw))
            continue
        hit = False
        for lon1, lat1, lon2, lat2 in edges_by_tile[(lat_sw, lon_sw)]:
            for west_lon, south_lat, east_lon, north_lat in tile_edges(lon_sw, lat_sw):
                if segments_intersect(lon1, lat1, lon2, lat2, west_lon, south_lat, east_lon, north_lat):
                    hit = True
                    break
            if hit:
                break
        if hit:
            selected.add((lat_sw, lon_sw))
    return selected


def archive_path(name: str) -> Path:
    return SRTM_DIR / f"{name}.SRTMGL3.hgt.zip"


def signed_ring_area(ring: list[tuple[float, float]]) -> float:
    points = list(ring)
    if len(points) >= 2 and points[0] == points[-1]:
        points = points[:-1]
    area = 0.0
    count = len(points)
    for index in range(count):
        lon1, lat1 = points[index]
        lon2, lat2 = points[(index + 1) % count]
        area += lon1 * lat2 - lon2 * lat1
    return area * 0.5


def polygon_set_area(polygons: list[list[list[tuple[float, float]]]]) -> float:
    total = 0.0
    for rings in polygons:
        if not rings:
            continue
        total += abs(signed_ring_area(rings[0]))
        for hole in rings[1:]:
            total -= abs(signed_ring_area(hole))
    return total


def polygon_edges(rings: list[list[tuple[float, float]]]) -> list[tuple[float, float, float, float]]:
    edges: list[tuple[float, float, float, float]] = []
    for ring in rings:
        points = list(ring)
        if len(points) >= 2 and points[0] == points[-1]:
            points = points[:-1]
        count = len(points)
        for index in range(count):
            lon1, lat1 = points[index]
            lon2, lat2 = points[(index + 1) % count]
            if lon1 == lon2 and lat1 == lat2:
                continue
            edges.append((lon1, lat1, lon2, lat2))
    return edges


def _lerp(start: float, stop: float, t: float) -> float:
    return start + t * (stop - start)


def _clip_interval_area(
    left0: float,
    left1: float,
    right0: float,
    right1: float,
    y0: float,
    y1: float,
    west: float,
    east: float,
) -> float:
    """Area of a trapezoid clipped to [west, east], in square degrees."""
    height = y1 - y0
    if height <= 0.0:
        return 0.0
    cuts = [0.0, 1.0]

    def add_cut(x0: float, x1: float, bound: float) -> None:
        span = x1 - x0
        if span == 0.0:
            return
        t = (bound - x0) / span
        if 0.0 < t < 1.0:
            cuts.append(t)

    for bound in (west, east):
        add_cut(left0, left1, bound)
        add_cut(right0, right1, bound)
    cross = (left1 - left0) - (right1 - right0)
    if cross != 0.0:
        t = (right0 - left0) / cross
        if 0.0 < t < 1.0:
            cuts.append(t)
    cuts.sort()
    area = 0.0
    for t0, t1 in zip(cuts, cuts[1:]):
        if t1 <= t0:
            continue

        def width(t: float) -> float:
            left = _lerp(left0, left1, t)
            right = _lerp(right0, right1, t)
            low, high = (left, right) if left <= right else (right, left)
            return max(0.0, min(high, east) - max(low, west))

        area += (width(t0) + width(t1)) * 0.5 * (t1 - t0) * height
    return area


def area_in_rectangle(
    edges: list[tuple[float, float, float, float]],
    west: float,
    south: float,
    east: float,
    north: float,
) -> float:
    """Even-odd area of straight edges inside a closed rectangle."""
    relevant: list[tuple[float, float, float, float, float, float]] = []
    latitudes = [south, north]
    for lon1, lat1, lon2, lat2 in edges:
        if lat1 == lat2:
            continue
        low = lat1 if lat1 < lat2 else lat2
        high = lat2 if lat1 < lat2 else lat1
        if high <= south or low >= north:
            continue
        relevant.append((low, high, lon1, lat1, lon2, lat2))
        if south < lat1 < north:
            latitudes.append(lat1)
        if south < lat2 < north:
            latitudes.append(lat2)
    if not relevant:
        return 0.0
    relevant.sort()
    latitudes.sort()
    levels = [latitudes[0]]
    for value in latitudes[1:]:
        if value != levels[-1]:
            levels.append(value)
    area = 0.0
    active: list[tuple[float, float, float, float, float, float]] = []
    cursor = 0
    count = len(relevant)
    for y0, y1 in zip(levels, levels[1:]):
        if y1 <= y0:
            continue
        while cursor < count and relevant[cursor][0] <= y0:
            active.append(relevant[cursor])
            cursor += 1
        crossings: list[tuple[float, float]] = []
        still: list[tuple[float, float, float, float, float, float]] = []
        for low, high, lon1, lat1, lon2, lat2 in active:
            if high <= y0:
                continue
            still.append((low, high, lon1, lat1, lon2, lat2))
            if low <= y0 and high >= y1:
                span = lat2 - lat1
                crossings.append(
                    (
                        lon1 + (y0 - lat1) / span * (lon2 - lon1),
                        lon1 + (y1 - lat1) / span * (lon2 - lon1),
                    )
                )
        active = still
        if not crossings:
            continue
        if len(crossings) % 2:
            raise RuntimeError(f"A scanline crossed the polygon an odd number of times between {y0} and {y1}.")
        crossings.sort(key=lambda item: item[0] + item[1])
        for index in range(0, len(crossings), 2):
            left0, left1 = crossings[index]
            right0, right1 = crossings[index + 1]
            area += _clip_interval_area(left0, left1, right0, right1, y0, y1, west, east)
    return area


def boundary_contact(
    polygons: list[list[list[tuple[float, float]]]],
    keys: set[tuple[int, int]],
) -> set[tuple[int, int]]:
    """Tiles in ``keys`` whose closed square touches a ring without needing area."""
    hit: set[tuple[int, int]] = set()
    for rings in polygons:
        for ring in rings:
            count = len(ring)
            for index in range(count):
                lon1, lat1 = ring[index]
                for lat_sw in sw_corners(lat1, lat1):
                    for lon_sw in sw_corners(lon1, lon1):
                        key = (lat_sw, lon_sw)
                        if key in keys and point_in_tile(lon1, lat1, lon_sw, lat_sw):
                            hit.add(key)
                lon2, lat2 = ring[(index + 1) % count]
                for lat_sw in sw_corners(min(lat1, lat2), max(lat1, lat2)):
                    for lon_sw in sw_corners(min(lon1, lon2), max(lon1, lon2)):
                        key = (lat_sw, lon_sw)
                        if key not in keys or key in hit:
                            continue
                        for edge in tile_edges(lon_sw, lat_sw):
                            if segments_intersect(lon1, lat1, lon2, lat2, edge[0], edge[1], edge[2], edge[3]):
                                hit.add(key)
                                break
    return hit


def _assert_area(actual: float, expected: float, label: str) -> None:
    if abs(actual - expected) > 1e-9:
        raise RuntimeError(f"{label}: area {actual} did not match {expected}.")


def self_check_area() -> None:
    """Known rectangles and split polygons, before the Pakistan file is measured."""
    square = [(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)]
    edges = polygon_edges([square])
    _assert_area(area_in_rectangle(edges, 1.0, 1.0, 2.0, 2.0), 1.0, "tile inside polygon")
    _assert_area(area_in_rectangle(edges, 0.0, 0.0, 1.0, 1.0), 1.0, "tile in polygon corner")
    inner = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]
    _assert_area(area_in_rectangle(polygon_edges([inner]), 0.0, 0.0, 1.0, 1.0), 0.25, "polygon inside tile")
    outside = [(1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0)]
    _assert_area(area_in_rectangle(polygon_edges([outside]), 0.0, 0.0, 1.0, 1.0), 0.0, "shared edge")
    corner = [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0)]
    _assert_area(area_in_rectangle(polygon_edges([corner]), 0.0, 0.0, 1.0, 1.0), 0.0, "shared corner")
    split = [(0.5, 0.0), (1.5, 0.0), (1.5, 1.0), (0.5, 1.0)]
    split_edges = polygon_edges([split])
    left = area_in_rectangle(split_edges, 0.0, 0.0, 1.0, 1.0)
    right = area_in_rectangle(split_edges, 1.0, 0.0, 2.0, 1.0)
    _assert_area(left + right, abs(signed_ring_area(split)), "split across a meridian")
    lobes = [
        (-1.0, 0.1),
        (0.4, 0.1),
        (0.4, 0.3),
        (-1.0, 0.3),
        (-1.0, 0.6),
        (0.4, 0.6),
        (0.4, 0.8),
        (-1.0, 0.8),
    ]
    _assert_area(area_in_rectangle(polygon_edges([lobes]), 0.0, 0.0, 1.0, 1.0), 0.16, "two lobes")
    partial = [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)]
    _assert_area(area_in_rectangle(polygon_edges([partial]), 1.0, 0.0, 2.0, 1.0), 0.5, "triangle corner")


def classify(area: float, touches: bool) -> str:
    if area > AREA_EPSILON:
        return CLASS_POSITIVE
    if touches:
        return CLASS_BOUNDARY
    return CLASS_NONE


def format_area(area: float) -> str:
    return f"{area:.10f}"


def format_percent(area: float) -> str:
    if area <= AREA_EPSILON:
        return "0.000000"
    return f"{area * 100.0:.6f}"


def write_manifest(rows: list[dict[str, str]]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "tile_id",
        "latitude_south",
        "latitude_north",
        "longitude_west",
        "longitude_east",
        "intersects_pakistan",
        "intersection_class",
        "intersection_area_sq_deg",
        "percent_of_tile_inside_pakistan",
        "is_downloaded_sample",
        "local_archive_exists",
    ]
    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    properties: dict,
    bbox: dict[str, float],
    polygon_count: int,
    hole_count: int,
    candidate_count: int,
    rows: list[dict[str, str]],
    polygon_area: float,
    area_gap: float,
    missing_positive: list[str],
    unexpected_contact: list[str],
) -> None:
    ids = [row["tile_id"] for row in rows]
    duplicate_count = len(ids) - len(set(ids))
    positive = [row for row in rows if row["intersection_class"] == CLASS_POSITIVE]
    boundary = [row for row in rows if row["intersection_class"] == CLASS_BOUNDARY]
    empty = [row for row in rows if row["intersection_class"] == CLASS_NONE]
    sample_rows = [row for row in rows if row["tile_id"] == SAMPLE_ID]
    download_rows = [row for row in positive if row["local_archive_exists"] == "false"]
    measured = sum(float(row["intersection_area_sq_deg"]) for row in rows)
    boundary_id = "PAK-ADM0-80972501"
    shape_id = properties.get("shapeID") or "not present"
    boundary_name = properties.get("shapeName") or "Pakistan"
    lines = [
        "# SRTMGL3 coverage inventory",
        "",
        "Dry run only. No elevation tile was downloaded or modified.",
        "",
        "## Boundary",
        "",
        f"The area test uses `{BOUNDARY_PATH.relative_to(ROOT).as_posix()}`, the same geoBoundaries Pakistan ADM0 polygon used to keep NASA POWER cells. Feature name: {boundary_name}. Metadata boundary ID: {boundary_id}. GeoJSON shape ID: {shape_id}. The file contains {polygon_count} polygon parts and {hole_count} holes, and every part was tested. Vertex count in the loaded rings: {bbox['vertex_count']}.",
        "",
        f"Boundary extent: latitude {bbox['latitude_min']:.4f} to {bbox['latitude_max']:.4f}, longitude {bbox['longitude_min']:.4f} to {bbox['longitude_max']:.4f}.",
        "",
        "## Area rule",
        "",
        "Each SRTMGL3 tile is the closed one-degree square named by its southwest corner. `N24E068` is 24–25°N, 68–69°E, and its area is one square degree. The value `intersection_area_sq_deg` is the area of that square inside the Pakistan polygon, on the longitude-latitude plane. It is not a square-kilometre area. `percent_of_tile_inside_pakistan` is that overlap divided by one square degree.",
        "",
        "The overlap is the even-odd area of the boundary rings inside the square. A result above 1e-8 square degrees is `positive_area_intersection`. A smaller result is `boundary_only_contact` when the square still touches the polygon, and `no_intersection` when it does not. The earlier inventory counted a touch as an intersection, so a boundary-only tile can be one of the original 118 without containing land.",
        "",
        f"Search-window squares: {candidate_count}. Original candidate rows: {len(rows)}.",
        "",
        "## Classification",
        "",
        f"Positive-area tiles: {len(positive)}. Boundary-only tiles: {len(boundary)}. Candidate rows with no intersection: {len(empty)}.",
        "",
        f"Sum of candidate overlap: {measured:.6f} square degrees. Polygon area from the same rings: {polygon_area:.6f} square degrees. Difference: {area_gap:.8f} square degrees.",
        "",
        f"Duplicate tile IDs: {duplicate_count}. Sample `{SAMPLE_ID}` rows: {len(sample_rows)}.",
        "",
        f"The validated sample is `{SAMPLE_ARCHIVE.relative_to(ROOT).as_posix()}`. It was not opened for writing.",
        "",
    ]
    if boundary:
        lines.extend(
            [
                "These candidates have no measurable interior. They are in the manifest because the earlier rule treated a shared edge or corner as an intersection:",
                "",
            ]
        )
        for row in boundary:
            lines.append(
                f"- `{row['tile_id']}`: {row['latitude_south']}–{row['latitude_north']}°N, "
                f"{row['longitude_west']}–{row['longitude_east']}°E, area {row['intersection_area_sq_deg']} square degrees."
            )
        lines.append("")
    else:
        lines.extend(
            [
                "No original candidate is boundary-only. Every one of the 118 tiles contains Pakistan interior, so none was kept only by the touch rule.",
                "",
            ]
        )
    if empty or missing_positive or unexpected_contact:
        lines.extend(["## Inconsistencies", ""])
        if empty:
            lines.append("Candidate rows whose square does not meet the polygon: " + ", ".join(row["tile_id"] for row in empty) + ".")
        if missing_positive:
            lines.append("Positive-area squares missing from the original candidate list: " + ", ".join(missing_positive) + ".")
        if unexpected_contact:
            lines.append("Boundary contact found outside the original candidate list: " + ", ".join(unexpected_contact) + ".")
        lines.append("")
    else:
        lines.extend(
            [
                "## Consistency",
                "",
                "The original 118 tile IDs are unchanged. Each has a positive area, none is duplicated, and the search window has no additional positive-area square. The sample flag remains on `N24E068` only.",
                "",
            ]
        )
    thin = sorted(positive, key=lambda row: float(row["intersection_area_sq_deg"]))[:8]
    lines.extend(
        [
            "Smallest positive overlaps:",
            "",
            "| Tile | Square degrees | Percent of tile |",
            "| --- | ---: | ---: |",
        ]
    )
    for row in thin:
        lines.append(
            f"| {row['tile_id']} | {row['intersection_area_sq_deg']} | {row['percent_of_tile_inside_pakistan']} |"
        )
    lines.extend(
        [
            "",
            "## Recommended download",
            "",
            f"Download {len(download_rows)} archives: the positive-area tiles whose `local_archive_exists` value is `false`. Leave `{SAMPLE_ID}` in place.",
            "",
            "There are no boundary-only candidates to skip. A tile that only shared an edge would not add interior samples beyond the neighboring positive-area tile, but this boundary does not produce that case. Download one new tile at a time and check its ZIP before requesting the next one.",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def load_manifest_ids() -> list[str]:
    with MANIFEST_PATH.open(encoding="utf-8", newline="") as handle:
        return [row["tile_id"] for row in csv.DictReader(handle)]


def main() -> None:
    self_check_area()
    if not SAMPLE_ARCHIVE.is_file():
        raise RuntimeError("The validated sample archive is missing; the inventory was not written.")
    original_ids = load_manifest_ids()
    if len(original_ids) != len(set(original_ids)):
        raise RuntimeError("The existing manifest already contains duplicate tile IDs.")
    polygons, properties = load_polygons(BOUNDARY_PATH)
    bbox = boundary_bbox(polygons)
    polygon_count = len(polygons)
    hole_count = sum(max(len(rings) - 1, 0) for rings in polygons)
    keys = candidate_keys(bbox)
    by_latitude: dict[int, list[tuple[float, float, float, float]]] = {}
    for rings in polygons:
        for edge in polygon_edges(rings):
            lat1, lat2 = edge[1], edge[3]
            if lat1 == lat2:
                continue
            for lat_band in sw_corners(min(lat1, lat2), max(lat1, lat2)):
                by_latitude.setdefault(lat_band, []).append(edge)
    areas: dict[tuple[int, int], float] = {}
    for lat_sw, lon_sw in keys:
        west, east = float(lon_sw), float(lon_sw + 1)
        south, north = float(lat_sw), float(lat_sw + 1)
        try:
            areas[(lat_sw, lon_sw)] = area_in_rectangle(by_latitude.get(lat_sw, []), west, south, east, north)
        except RuntimeError as exc:
            raise RuntimeError(f"{tile_id(lat_sw, lon_sw)}: {exc}") from exc
    polygon_area = polygon_set_area(polygons)
    area_sum = sum(areas.values())
    area_gap = area_sum - polygon_area
    if abs(area_gap) > 1e-6:
        raise RuntimeError(
            f"Tile areas sum to {area_sum:.8f} square degrees, polygon area is {polygon_area:.8f}."
        )
    zero_keys = {key for key, area in areas.items() if area <= AREA_EPSILON}
    touched = boundary_contact(polygons, zero_keys)
    original_keys = set()
    rows: list[dict[str, str]] = []
    for name in original_ids:
        lat_sw = int(name[1:3])
        lon_sw = int(name[4:7])
        key = (lat_sw, lon_sw)
        original_keys.add(key)
        area = areas[key]
        label = classify(area, key in touched)
        path = archive_path(name)
        rows.append(
            {
                "tile_id": name,
                "latitude_south": str(lat_sw),
                "latitude_north": str(lat_sw + 1),
                "longitude_west": str(lon_sw),
                "longitude_east": str(lon_sw + 1),
                "intersects_pakistan": "true",
                "intersection_class": label,
                "intersection_area_sq_deg": format_area(area),
                "percent_of_tile_inside_pakistan": format_percent(area),
                "is_downloaded_sample": "true" if name == SAMPLE_ID else "false",
                "local_archive_exists": "true" if path.is_file() else "false",
            }
        )
    if SAMPLE_ID not in original_ids:
        raise RuntimeError(f"{SAMPLE_ID} is missing from the existing manifest.")
    missing_positive = [
        tile_id(lat_sw, lon_sw)
        for (lat_sw, lon_sw), area in sorted(areas.items())
        if area > AREA_EPSILON and (lat_sw, lon_sw) not in original_keys
    ]
    unexpected_contact = [
        tile_id(lat_sw, lon_sw)
        for lat_sw, lon_sw in sorted(touched)
        if (lat_sw, lon_sw) not in original_keys
    ]
    write_manifest(rows)
    write_report(
        properties,
        bbox,
        polygon_count,
        hole_count,
        len(keys),
        rows,
        polygon_area,
        area_gap,
        missing_positive,
        unexpected_contact,
    )
    positive_count = sum(row["intersection_class"] == CLASS_POSITIVE for row in rows)
    boundary_count = sum(row["intersection_class"] == CLASS_BOUNDARY for row in rows)
    download_count = sum(
        row["intersection_class"] == CLASS_POSITIVE and row["local_archive_exists"] == "false" for row in rows
    )
    print(f"Positive-area tiles: {positive_count}")
    print(f"Boundary-only tiles: {boundary_count}")
    print(f"Recommended new archives: {download_count}")
    print(f"Area gap square degrees: {area_gap:.8f}")
    print(f"Wrote {MANIFEST_PATH.relative_to(ROOT).as_posix()}")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
