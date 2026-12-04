"""Extract a Pakistan vehicle-road network from the Geofabrik OSM PBF.

The raw PBF is read only. Ways keep their original tags. The processed file
is a spatial filter to the geoBoundaries ADM0 outline, not a distance grid
and not a suitability score. A mapped road does not mean a site can legally
or physically be reached.

    .venv\\Scripts\\python.exe src\\solar_site\\osm_roads.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import osmium

from collect_nasa_power_monthly import boundary_bbox, load_polygons, polygon_contains
from srtm_slope import ground_spacing_m


ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0.geojson"
METADATA_PATH = ROOT / "data" / "raw" / "boundaries" / "geoboundaries_PAK_ADM0_metadata.json"
PBF_PATH = ROOT / "data" / "raw" / "osm" / "geofabrik" / "pakistan-261120.osm.pbf"
ROADS_PATH = ROOT / "data" / "processed" / "osm" / "pakistan_vehicle_roads.geojsonl"
COUNTS_PATH = ROOT / "data" / "processed" / "osm" / "osm_road_class_counts.csv"
META_PATH = ROOT / "data" / "processed" / "osm" / "pakistan_vehicle_roads_metadata.json"
REPORT_PATH = ROOT / "docs" / "OSM_ROAD_REPORT.md"

PBF_URL = "https://download.geofabrik.de/asia/pakistan/pakistan-261120.osm.pbf"
PBF_BYTES = 158_155_685
PBF_MD5 = "012b44e7955f527d793b50bb468ffd1f"
PBF_LAST_MODIFIED = "Sat, 21 Nov 2026 01:00:42 GMT"
SOURCE_PAGE = "https://download.geofabrik.de/asia/pakistan.html"

CELL = 0.05
EDGE_BIN = 0.25
INSIDE = 1
OUTSIDE = 2
BOUNDARY = 3

# These highway values stay in the vehicle-access file as separate classes.
# track is kept so rural mapped tracks are not thrown away; it is not treated
# as a sealed highway. Link tags stay separate from the roads they join.
VEHICLE_HIGHWAYS = (
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "motorway_link",
    "trunk_link",
    "primary_link",
    "secondary_link",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "road",
    "track",
)
VEHICLE_SET = set(VEHICLE_HIGHWAYS)


class BoundaryGrid:
    """Coarse inside/outside cells, with an exact even-odd test on the border.

    The ray is cast east and matches ``polygon_contains``. Edges are straight
    longitude-latitude chords. A cell is INSIDE or OUTSIDE only when no chord
    meets that cell. Points in a BOUNDARY cell use the exact ray.
    """

    def __init__(self, polygons: list) -> None:
        lat0: list[float] = []
        lat1: list[float] = []
        lon0: list[float] = []
        lon1: list[float] = []
        for rings in polygons:
            for ring in rings:
                count = len(ring)
                for index in range(count):
                    x1, y1 = ring[index]
                    x2, y2 = ring[(index + 1) % count]
                    if x1 == x2 and y1 == y2:
                        continue
                    if y1 == y2:
                        lat0.append(y1)
                        lat1.append(y1)
                        lon0.append(x1)
                        lon1.append(x2)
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
        self._bins: dict[int, np.ndarray] = {}
        grouped: dict[int, list[int]] = {}
        for index, (lower, upper) in enumerate(zip(self.lat0, self.lat1)):
            first = int(math.floor(lower / EDGE_BIN))
            last = int(math.floor(upper / EDGE_BIN))
            for key in range(first, last + 1):
                grouped.setdefault(key, []).append(index)
        self._bins = {key: np.asarray(values, dtype=np.int32) for key, values in grouped.items()}
        bounds = boundary_bbox(polygons)
        self.origin_lon = math.floor(bounds["longitude_min"] / CELL) * CELL - CELL
        self.origin_lat = math.floor(bounds["latitude_min"] / CELL) * CELL - CELL
        self.n_lon = int(math.ceil((bounds["longitude_max"] - self.origin_lon) / CELL)) + 2
        self.n_lat = int(math.ceil((bounds["latitude_max"] - self.origin_lat) / CELL)) + 2
        self.status = np.full((self.n_lat, self.n_lon), OUTSIDE, dtype=np.uint8)
        touched = np.zeros((self.n_lat, self.n_lon), dtype=bool)
        lon_lo = np.minimum(self.lon0, self.lon1)
        lon_hi = np.maximum(self.lon0, self.lon1)
        for lower, upper, left, right in zip(self.lat0, self.lat1, lon_lo, lon_hi):
            row0 = max(0, int(math.floor((min(lower, upper) - self.origin_lat) / CELL)))
            row1 = min(self.n_lat - 1, int(math.floor((max(lower, upper) - self.origin_lat) / CELL)))
            col0 = max(0, int(math.floor((left - self.origin_lon) / CELL)))
            col1 = min(self.n_lon - 1, int(math.floor((right - self.origin_lon) / CELL)))
            if row1 >= row0 and col1 >= col0:
                touched[row0 : row1 + 1, col0 : col1 + 1] = True
        for row in range(self.n_lat):
            latitude = self.origin_lat + (row + 0.5) * CELL
            crossings = self.crossings(latitude)
            longitudes = self.origin_lon + (np.arange(self.n_lon) + 0.5) * CELL
            east = crossings.size - np.searchsorted(crossings, longitudes, side="right")
            inside = (east & 1) == 1
            open_cells = ~touched[row]
            self.status[row, open_cells & inside] = INSIDE
            self.status[row, open_cells & ~inside] = OUTSIDE
            self.status[row, touched[row]] = BOUNDARY

    def crossings(self, latitude: float) -> np.ndarray:
        indexes = self._bins.get(int(math.floor(latitude / EDGE_BIN)))
        if indexes is None or indexes.size == 0:
            return np.empty(0, dtype=np.float64)
        lower = self.lat0[indexes]
        upper = self.lat1[indexes]
        selected = indexes[(lower <= latitude) & (latitude < upper)]
        if selected.size == 0:
            return np.empty(0, dtype=np.float64)
        span = self.lat1[selected] - self.lat0[selected]
        fraction = (latitude - self.lat0[selected]) / span
        return np.sort(self.lon0[selected] + fraction * (self.lon1[selected] - self.lon0[selected]))

    def contains(self, longitude: float, latitude: float) -> bool:
        found = self.crossings(latitude)
        east = found.size - int(np.searchsorted(found, longitude, side="right"))
        return bool(east & 1)

    def cell_status(self, longitude: float, latitude: float) -> int:
        column = int(math.floor((longitude - self.origin_lon) / CELL))
        row = int(math.floor((latitude - self.origin_lat) / CELL))
        if row < 0 or column < 0 or row >= self.n_lat or column >= self.n_lon:
            return OUTSIDE
        return int(self.status[row, column])

    def point_inside(self, longitude: float, latitude: float) -> bool:
        status = self.cell_status(longitude, latitude)
        if status == INSIDE:
            return True
        if status == OUTSIDE:
            return False
        return self.contains(longitude, latitude)

    def segment_hits(self, lon1: float, lat1: float, lon2: float, lat2: float) -> bool:
        south, north = (lat1, lat2) if lat1 <= lat2 else (lat2, lat1)
        west, east = (lon1, lon2) if lon1 <= lon2 else (lon2, lon1)
        first = int(math.floor(south / EDGE_BIN))
        last = int(math.floor(north / EDGE_BIN))
        for key in range(first, last + 1):
            indexes = self._bins.get(key)
            if indexes is None:
                continue
            left = np.minimum(self.lon0[indexes], self.lon1[indexes])
            right = np.maximum(self.lon0[indexes], self.lon1[indexes])
            low = np.minimum(self.lat0[indexes], self.lat1[indexes])
            high = np.maximum(self.lat0[indexes], self.lat1[indexes])
            overlap = (high >= south) & (low <= north) & (right >= west) & (left <= east)
            for index in indexes[overlap]:
                if _segments_intersect(
                    lon1, lat1, lon2, lat2,
                    float(self.lon0[index]), float(self.lat0[index]),
                    float(self.lon1[index]), float(self.lat1[index]),
                ):
                    return True
        return False


def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_intersect(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float, dx: float, dy: float
) -> bool:
    o1 = _orient(ax, ay, bx, by, cx, cy)
    o2 = _orient(ax, ay, bx, by, dx, dy)
    o3 = _orient(cx, cy, dx, dy, ax, ay)
    o4 = _orient(cx, cy, dx, dy, bx, by)
    if o1 == 0 and o2 == 0 and o3 == 0 and o4 == 0:
        return not (
            max(ax, bx) < min(cx, dx)
            or max(cx, dx) < min(ax, bx)
            or max(ay, by) < min(cy, dy)
            or max(cy, dy) < min(ay, by)
        )
    return o1 * o2 <= 0 and o3 * o4 <= 0


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_pbf() -> str:
    if not PBF_PATH.is_file():
        raise RuntimeError(f"Missing raw PBF: {PBF_PATH}")
    size = PBF_PATH.stat().st_size
    if size != PBF_BYTES:
        raise RuntimeError(f"PBF size is {size}, not the Geofabrik length {PBF_BYTES}.")
    digest = file_md5(PBF_PATH)
    if digest != PBF_MD5:
        raise RuntimeError(f"PBF MD5 is {digest}, not {PBF_MD5}.")
    timestamp = ""
    reader = osmium.io.Reader(str(PBF_PATH))
    try:
        timestamp = reader.header().get("osmosis_replication_timestamp") or ""
    finally:
        reader.close()
    return timestamp


def clean_coordinates(nodes) -> list[tuple[float, float]] | None:
    coordinates: list[tuple[float, float]] = []
    try:
        for node in nodes:
            longitude = float(node.lon)
            latitude = float(node.lat)
            if not math.isfinite(longitude) or not math.isfinite(latitude):
                return None
            if abs(longitude) > 180 or abs(latitude) > 90:
                return None
            if coordinates and coordinates[-1] == (longitude, latitude):
                continue
            coordinates.append((longitude, latitude))
    except osmium.InvalidLocationError:
        return None
    if len(coordinates) < 2:
        return None
    return coordinates


def way_length_m(coordinates: list[tuple[float, float]]) -> float:
    longitudes = np.asarray([point[0] for point in coordinates], dtype=np.float64)
    latitudes = np.asarray([point[1] for point in coordinates], dtype=np.float64)
    mid_lat = (latitudes[:-1] + latitudes[1:]) * 0.5
    east, north = ground_spacing_m(mid_lat, np.abs(np.diff(longitudes)), np.abs(np.diff(latitudes)))
    return float(np.hypot(east, north).sum())


def _segment_status(grid: BoundaryGrid, start: tuple[float, float], end: tuple[float, float]) -> str:
    """Return inside, boundary, or outside for the cells a segment crosses."""
    span = max(abs(end[0] - start[0]), abs(end[1] - start[1]))
    steps = max(1, int(span / (CELL * 0.25)) + 1)
    saw_boundary = False
    for step in range(steps + 1):
        weight = step / steps
        longitude = start[0] + weight * (end[0] - start[0])
        latitude = start[1] + weight * (end[1] - start[1])
        status = grid.cell_status(longitude, latitude)
        if status == INSIDE:
            return "inside"
        if status == BOUNDARY:
            saw_boundary = True
    return "boundary" if saw_boundary else "outside"


def relation(grid: BoundaryGrid, coordinates: list[tuple[float, float]]) -> str:
    for longitude, latitude in coordinates:
        if grid.point_inside(longitude, latitude):
            return "inside"
    for start, end in zip(coordinates, coordinates[1:]):
        status = _segment_status(grid, start, end)
        if status == "inside":
            return "crossing"
        if status == "boundary" and grid.segment_hits(start[0], start[1], end[0], end[1]):
            return "crossing"
    return "outside"


class RoadExtractor(osmium.SimpleHandler):
    def __init__(self, grid: BoundaryGrid, output) -> None:
        super().__init__()
        self.grid = grid
        self.output = output
        self.seen: set[int] = set()
        self.kept = Counter()
        self.excluded = Counter()
        self.length_m = Counter()
        self.ways_seen = 0
        self.duplicate_ids = 0
        self.invalid = 0
        self.incomplete = 0
        self.outside = 0
        self.inside = 0
        self.crossing = 0
        self.missing_name = 0
        self.missing_ref = 0
        self.written = 0
        self.min_lon = math.inf
        self.min_lat = math.inf
        self.max_lon = -math.inf
        self.max_lat = -math.inf

    def way(self, way) -> None:
        self.ways_seen += 1
        if self.ways_seen % 250_000 == 0:
            print(
                f"Ways read {self.ways_seen}; vehicle ways written {self.written}",
                flush=True,
            )
        highway = way.tags.get("highway")
        if not highway:
            return
        if highway not in VEHICLE_SET:
            self.excluded[highway] += 1
            return
        if way.id in self.seen:
            self.duplicate_ids += 1
            return
        try:
            coordinates = clean_coordinates(way.nodes)
        except osmium.InvalidLocationError:
            coordinates = None
        if coordinates is None:
            self.invalid += 1
            return
        kind = relation(self.grid, coordinates)
        if kind == "outside":
            self.outside += 1
            return
        tags = {item.k: item.v for item in way.tags}
        feature = {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coordinates},
            "properties": {
                "osm_id": int(way.id),
                "highway": highway,
                "tags": tags,
            },
        }
        self.output.write(json.dumps(feature, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.seen.add(int(way.id))
        self.kept[highway] += 1
        self.length_m[highway] += way_length_m(coordinates)
        self.written += 1
        if kind == "inside":
            self.inside += 1
        else:
            self.crossing += 1
        if "name" not in tags:
            self.missing_name += 1
        if "ref" not in tags:
            self.missing_ref += 1
        for longitude, latitude in coordinates:
            self.min_lon = min(self.min_lon, longitude)
            self.min_lat = min(self.min_lat, latitude)
            self.max_lon = max(self.max_lon, longitude)
            self.max_lat = max(self.max_lat, latitude)


def check_boundary(grid: BoundaryGrid, polygons) -> None:
    probes = (
        (67.01, 24.86, True),
        (74.34, 31.52, True),
        (66.99, 30.18, True),
        (60.50, 28.00, False),
        (78.00, 32.00, False),
        (67.00, 23.00, False),
    )
    for longitude, latitude, expected in probes:
        ray = grid.contains(longitude, latitude)
        reference = polygon_contains(polygons, longitude, latitude)
        if ray != reference or ray != expected:
            raise RuntimeError(
                f"Boundary test failed at {longitude}, {latitude}: ray {ray}, reference {reference}."
            )


def validate_output(grid: BoundaryGrid, polygons, written: int) -> dict:
    seen: set[int] = set()
    checked = 0
    disagreements = 0
    bad_class = 0
    bad_geometry = 0
    lines = 0
    with ROADS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            lines += 1
            feature = json.loads(line)
            props = feature["properties"]
            highway = props.get("highway")
            osm_id = props.get("osm_id")
            coordinates = feature["geometry"]["coordinates"]
            if highway not in VEHICLE_SET or feature["geometry"]["type"] != "LineString":
                bad_class += 1
            if not isinstance(coordinates, list) or len(coordinates) < 2:
                bad_geometry += 1
                continue
            if osm_id in seen:
                raise RuntimeError(f"Duplicate osm_id {osm_id} in the processed roads.")
            seen.add(osm_id)
            if checked < 40:
                longitude, latitude = coordinates[len(coordinates) // 2]
                if grid.point_inside(longitude, latitude) != polygon_contains(polygons, longitude, latitude):
                    disagreements += 1
                checked += 1
    if lines != written or len(seen) != written:
        raise RuntimeError(f"Processed line count {lines} does not match written ways {written}.")
    if bad_class or bad_geometry or disagreements:
        raise RuntimeError(
            f"Validation failed: bad class {bad_class}, bad geometry {bad_geometry}, "
            f"boundary disagreements {disagreements}."
        )
    return {"lines": lines, "checked_points": checked}


def write_counts(extractor: RoadExtractor) -> None:
    COUNTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = COUNTS_PATH.with_suffix(".csv.partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["highway", "network_role", "way_count", "length_km"])
        for highway in VEHICLE_HIGHWAYS:
            length_km = extractor.length_m[highway] / 1000.0
            writer.writerow([highway, "vehicle", extractor.kept[highway], f"{length_km:.3f}"])
        for highway, count in extractor.excluded.most_common():
            writer.writerow([highway, "excluded", count, ""])
    temporary.replace(COUNTS_PATH)


def write_metadata(timestamp: str) -> None:
    payload = {
        "source": "OpenStreetMap, Geofabrik Pakistan extract",
        "source_page": SOURCE_PAGE,
        "source_url": PBF_URL,
        "source_file": PBF_PATH.relative_to(ROOT).as_posix(),
        "bytes": PBF_BYTES,
        "md5": PBF_MD5,
        "last_modified_http": PBF_LAST_MODIFIED,
        "osmosis_replication_timestamp": timestamp,
        "license": "Open Database License 1.0",
        "license_url": "https://opendatacommons.org/licenses/odbl/",
        "attribution": "Copyright OpenStreetMap contributors. Extract processed by Geofabrik GmbH.",
        "crs": "OGC:CRS84",
        "boundary": BOUNDARY_PATH.relative_to(ROOT).as_posix(),
        "processed_file": ROADS_PATH.relative_to(ROOT).as_posix(),
        "vehicle_highways": list(VEHICLE_HIGHWAYS),
        "limitation": "Distance to a mapped road is not legal access and is not proof that a vehicle can reach a site.",
    }
    temporary = META_PATH.with_suffix(".json.partial")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(META_PATH)


def write_report(extractor: RoadExtractor, timestamp: str, validation: dict, metadata: dict, bbox: dict) -> None:
    kept_total = sum(extractor.kept.values())
    excluded_total = sum(extractor.excluded.values())
    length_km = sum(extractor.length_m.values()) / 1000.0
    lines = [
        "# OSM road network",
        "",
        "This step keeps a vehicle-road network for later accessibility features. It does not compute distance to a site and it does not score suitability. A mapped road is not legal permission to enter land, and it is not proof that a construction vehicle can use the road.",
        "",
        "## Source",
        "",
        f"The file is the Geofabrik Pakistan extract `{PBF_PATH.name}`, saved from `{PBF_URL}`. The public page is `{SOURCE_PAGE}`. HTTP Last-Modified is {PBF_LAST_MODIFIED}. Size is {PBF_BYTES} bytes. MD5 is `{PBF_MD5}`. The PBF header timestamp is `{timestamp}`.",
        "",
        "License: Open Database License 1.0 (https://opendatacommons.org/licenses/odbl/). Attribution: Copyright OpenStreetMap contributors. The extract is processed by Geofabrik GmbH. The public file omits user names, user IDs, and changeset IDs. The older inventory in `docs/DATA_ACCESS_REPORT.md` described the 13 November 2026 page and did not download a PBF. This file is the 20 November 2026 extract.",
        "",
        f"The analysis boundary is `{BOUNDARY_PATH.relative_to(ROOT).as_posix()}`, geoBoundaries Pakistan ADM0, boundary ID {metadata.get('boundaryID', '')}, CRS OGC:CRS84. Loaded bounds are longitude {bbox['longitude_min']:.6f} to {bbox['longitude_max']:.6f} and latitude {bbox['latitude_min']:.6f} to {bbox['latitude_max']:.6f}. `data/raw/osm/pakistan.poly` is the Geofabrik outline and was not used as this boundary.",
        "",
        "OSM coordinates and the ADM0 file are both longitude, latitude on WGS84. No reprojection was applied. The processed CRS is OGC:CRS84.",
        "",
        "## Filtering",
        "",
        "Only ways with a `highway` tag are considered. Nodes, route relations, and ways without `highway` are not a road geometry in this file. Each kept way retains every original tag in the `tags` property. The `highway` value is also copied to the top level so classes stay separate.",
        "",
        "Kept in the vehicle-access network, each as its own class: "
        + ", ".join(VEHICLE_HIGHWAYS)
        + ". `track` is included because rural solar sites are often near a mapped track. A track is not recorded here as a sealed public road. Link classes stay separate from motorway, trunk, primary, secondary, and tertiary.",
        "",
        "Excluded from the vehicle-access file: footway, path, pedestrian, steps, corridor, bridleway, cycleway, construction, and every other `highway` value that is not in the kept list. Their way counts are in the class table. Those geometries were not written. Point features such as street lamps and bus stops never enter this line file.",
        "",
        "A kept way is written when one of its vertices is inside the ADM0 polygon, or when one of its segments crosses a polygon edge. The geometry is not cut at the border. A way that crosses into a neighbouring country can still contain vertices outside Pakistan. That is a spatial filter, not a clipped intersection. The inclusion ray is the same even-odd east test used for the POWER cells, on straight longitude-latitude chords.",
        "",
        "Lengths sum the WGS84 east-west and north-south ground distance of each segment at the segment's midpoint latitude, using the same radii as `srtm_slope.ground_spacing_m`. The length is a description of the mapped network. It is not a site-distance feature.",
        "",
        "## Validation",
        "",
        f"PBF size and MD5 match the Geofabrik response. Boundary probes at Karachi, Lahore, and Quetta fall inside, and probes in Iran, India, and the Arabian Sea fall outside, in agreement with `polygon_contains`. Processed features re-read: {validation['lines']}. Midpoint boundary checks on {validation['checked_points']} features agreed. Duplicate `osm_id` values: {extractor.duplicate_ids}. Invalid or incomplete ways dropped: {extractor.invalid}. Ways of a kept class that fall outside the outline: {extractor.outside}.",
        "",
        f"Ways read in the PBF: {extractor.ways_seen}. Vehicle ways written: {kept_total}. Of those, {extractor.inside} have a vertex inside the outline and {extractor.crossing} are kept only because a segment crosses the outline. Excluded highway ways: {excluded_total}. Kept ways with no name tag: {extractor.missing_name}. Kept ways with no ref tag: {extractor.missing_ref}. Missing names are normal on OSM and were not deleted.",
        "",
        f"Coordinate extent of written vertices: longitude {extractor.min_lon:.6f} to {extractor.max_lon:.6f}, latitude {extractor.min_lat:.6f} to {extractor.max_lat:.6f}. Approximate network length: {length_km:.1f} km.",
        "",
        "## Counts",
        "",
        "| Highway | Role | Ways | Length km |",
        "|---|---|---:|---:|",
    ]
    for highway in VEHICLE_HIGHWAYS:
        lines.append(
            f"| {highway} | vehicle | {extractor.kept[highway]} | {extractor.length_m[highway] / 1000.0:.1f} |"
        )
    for highway, count in extractor.excluded.most_common():
        lines.append(f"| {highway} | excluded | {count} |  |")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "The Geofabrik extract is larger than the ADM0 outline, so neighbouring roads were filtered out rather than treated as Pakistan. OSM completeness varies by district. A short mapped-road distance, once it is calculated in a later feature step, will still not measure grid connection, land ownership, or whether the road can carry construction traffic.",
            "",
            f"Raw extract: `{PBF_PATH.relative_to(ROOT).as_posix()}`.",
            f"Roads: `{ROADS_PATH.relative_to(ROOT).as_posix()}`.",
            f"Counts: `{COUNTS_PATH.relative_to(ROOT).as_posix()}`.",
            f"Source note: `{META_PATH.relative_to(ROOT).as_posix()}`.",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    timestamp = verify_pbf()
    print(f"PBF verified. Header timestamp {timestamp}.", flush=True)
    polygons, _properties = load_polygons(BOUNDARY_PATH)
    bbox = boundary_bbox(polygons)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    grid = BoundaryGrid(polygons)
    check_boundary(grid, polygons)
    print("Boundary grid matches the ADM0 probes.", flush=True)
    ROADS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = ROADS_PATH.with_suffix(".geojsonl.partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        extractor = RoadExtractor(grid, output)
        extractor.apply_file(str(PBF_PATH), locations=True)
    if extractor.duplicate_ids:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Duplicate way ids: {extractor.duplicate_ids}.")
    if extractor.written <= 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("No vehicle roads were kept.")
    temporary.replace(ROADS_PATH)
    validation = validate_output(grid, polygons, extractor.written)
    write_counts(extractor)
    write_metadata(timestamp)
    write_report(extractor, timestamp, validation, metadata, bbox)
    print(
        f"Vehicle ways {extractor.written}. Excluded highway ways {sum(extractor.excluded.values())}. "
        f"Outside ways {extractor.outside}. Invalid ways {extractor.invalid}.",
        flush=True,
    )
    print(f"Wrote {ROADS_PATH.relative_to(ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        raise
