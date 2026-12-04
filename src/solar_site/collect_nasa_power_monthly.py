"""Collect native-resolution NASA POWER monthly irradiance for Pakistan.

The observations are the API feature coordinates. This script does not
interpolate them onto a finer grid and does not copy one cell onto many
locations.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe src\\solar_site\\collect_nasa_power_monthly.py

Existing Phase 1 samples in data/raw/nasa_power/ are not overwritten.
A raw monthly response that is already on disk is reused.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW_POWER = ROOT / "data" / "raw" / "nasa_power"
RAW_MONTHLY = RAW_POWER / "monthly"
RAW_BOUNDARY = ROOT / "data" / "raw" / "boundaries"
PROCESSED = ROOT / "data" / "processed"
REPORT_PATH = ROOT / "docs" / "DATA_COLLECTION_REPORT.md"

PARAMETER = "ALLSKY_SFC_SW_DWN"
COMMUNITY = "RE"
MONTHLY_URL = "https://power.larc.nasa.gov/api/temporal/monthly/regional"
BOUNDARY_META_URL = "https://www.geoboundaries.org/api/current/gbOpen/PAK/ADM0/"
# Verified with point requests on 15 November 2026. The combined header lists
# both archives. Separate windows keep each raw file tied to one source label.
TIME_WINDOWS = (("1984", "2000"), ("2001", "2026"))
TILE_SPAN = 10
MIN_TILE_SPAN = 2
REQUEST_PAUSE_SECONDS = 1.0
TIMEOUT = (30, 300)
MAX_ATTEMPTS = 3

SESSION = requests.Session()
SESSION.headers.update(
    {"User-Agent": "SolarSiteIntelligence-POWER-monthly/1.0 (educational; IDS course project)"}
)


def save_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get_json(url: str, params: dict | None = None) -> requests.Response:
    last_error = "no attempt"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = SESSION.get(url, params=params, timeout=TIMEOUT)
            if response.status_code >= 500 or response.status_code == 429:
                last_error = f"HTTP {response.status_code}"
                time.sleep(5 * attempt)
                continue
            return response
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(5 * attempt)
    raise RuntimeError(f"Request failed after {MAX_ATTEMPTS} attempts: {url} ({last_error})")


def download_boundary() -> dict:
    """Save the geoBoundaries Pakistan ADM0 files unless they are already present."""
    meta_path = RAW_BOUNDARY / "geoboundaries_PAK_ADM0_metadata.json"
    geo_path = RAW_BOUNDARY / "geoboundaries_PAK_ADM0.geojson"
    if meta_path.exists() and geo_path.exists() and geo_path.stat().st_size > 1000:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        geometry_bytes = geo_path.read_bytes()
        return {
            "metadata": metadata,
            "metadata_path": meta_path,
            "geojson_path": geo_path,
            "sha256": sha256(geometry_bytes),
            "bytes": len(geometry_bytes),
            "reused_existing_files": True,
        }

    response = get_json(BOUNDARY_META_URL)
    if response.status_code != 200:
        raise RuntimeError(
            "Pakistan boundary metadata was unavailable. "
            f"GET {BOUNDARY_META_URL} returned HTTP {response.status_code}. "
            f"Body: {response.text[:500]}"
        )
    metadata = response.json()
    geometry_url = metadata.get("gjDownloadURL")
    if not geometry_url:
        raise RuntimeError(
            "geoBoundaries metadata did not include gjDownloadURL. "
            "No substitute boundary was used."
        )
    geometry = get_json(geometry_url)
    if geometry.status_code != 200 or len(geometry.content) < 1000:
        raise RuntimeError(
            "Pakistan boundary GeoJSON was unavailable. "
            f"GET {geometry_url} returned HTTP {geometry.status_code} "
            f"and {len(geometry.content)} bytes."
        )
    # New filenames. Do not replace the Geofabrik extract outline.
    save_text(meta_path, json.dumps(metadata, indent=2))
    save_bytes(geo_path, geometry.content)
    return {
        "metadata": metadata,
        "metadata_path": meta_path,
        "geojson_path": geo_path,
        "sha256": sha256(geometry.content),
        "bytes": len(geometry.content),
        "reused_existing_files": False,
    }


def _rings_from_geometry(geometry: dict) -> list[list[list[tuple[float, float]]]]:
    gtype = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if gtype == "Polygon":
        polygons = [coordinates]
    elif gtype == "MultiPolygon":
        polygons = coordinates
    else:
        raise RuntimeError(f"Unsupported boundary geometry type: {gtype}")
    parsed: list[list[list[tuple[float, float]]]] = []
    for polygon in polygons:
        rings = []
        for ring in polygon:
            rings.append([(float(point[0]), float(point[1])) for point in ring])
        if rings:
            parsed.append(rings)
    if not parsed:
        raise RuntimeError("The boundary file contained no polygon rings.")
    return parsed


def load_polygons(path: Path) -> tuple[list[list[list[tuple[float, float]]]], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    polygons: list[list[list[tuple[float, float]]]] = []
    properties: dict = {}
    kind = payload.get("type")
    if kind == "FeatureCollection":
        for feature in payload.get("features") or []:
            polygons.extend(_rings_from_geometry(feature.get("geometry") or {}))
            if not properties:
                properties = feature.get("properties") or {}
    elif kind == "Feature":
        polygons.extend(_rings_from_geometry(payload.get("geometry") or {}))
        properties = payload.get("properties") or {}
    elif kind in ("Polygon", "MultiPolygon"):
        polygons.extend(_rings_from_geometry(payload))
    else:
        raise RuntimeError(f"Unsupported GeoJSON type: {kind}")
    return polygons, properties


def _ring_contains(ring: list[tuple[float, float]], lon: float, lat: float) -> bool:
    inside = False
    count = len(ring)
    for index in range(count):
        lon1, lat1 = ring[index]
        lon2, lat2 = ring[(index + 1) % count]
        if (lat1 > lat) != (lat2 > lat):
            crossing_lon = (lon2 - lon1) * (lat - lat1) / (lat2 - lat1) + lon1
            if lon < crossing_lon:
                inside = not inside
    return inside


def polygon_contains(polygons: list[list[list[tuple[float, float]]]], lon: float, lat: float) -> bool:
    for rings in polygons:
        if not rings or not _ring_contains(rings[0], lon, lat):
            continue
        if any(_ring_contains(hole, lon, lat) for hole in rings[1:]):
            continue
        return True
    return False


def boundary_bbox(polygons: list[list[list[tuple[float, float]]]]) -> dict[str, float]:
    points = [point for rings in polygons for ring in rings for point in ring]
    lons = [point[0] for point in points]
    lats = [point[1] for point in points]
    return {
        "longitude_min": min(lons),
        "longitude_max": max(lons),
        "latitude_min": min(lats),
        "latitude_max": max(lats),
        "vertex_count": len(points),
    }


def covering_tiles(bbox: dict[str, float]) -> list[tuple[int, int, int, int]]:
    """Integer degree tiles that cover the boundary box.

    The monthly regional API includes cell centres where
    min <= centre < max, and it rejects a range shorter than 2 degrees.
    """
    lat0 = math.floor(bbox["latitude_min"])
    lat1 = math.ceil(bbox["latitude_max"])
    lon0 = math.floor(bbox["longitude_min"])
    lon1 = math.ceil(bbox["longitude_max"])

    def edges(start: int, stop: int) -> list[tuple[int, int]]:
        cuts: list[tuple[int, int]] = []
        cursor = start
        while cursor < stop:
            nxt = min(cursor + TILE_SPAN, stop)
            cuts.append((cursor, nxt))
            cursor = nxt
        if len(cuts) >= 2 and (cuts[-1][1] - cuts[-1][0]) < MIN_TILE_SPAN:
            previous = cuts[-2]
            cuts[-2] = (previous[0], cuts[-1][1])
            cuts.pop()
        for left, right in cuts:
            if (right - left) < MIN_TILE_SPAN:
                raise RuntimeError(
                    f"Could not cover {start} to {stop} with a regional range of at least {MIN_TILE_SPAN} degrees."
                )
        return cuts

    return [
        (lat_a, lat_b, lon_a, lon_b)
        for lat_a, lat_b in edges(lat0, lat1)
        for lon_a, lon_b in edges(lon0, lon1)
    ]


def tile_path(lat_a: int, lat_b: int, lon_a: int, lon_b: int, start: str, end: str) -> Path:
    return RAW_MONTHLY / (
        f"monthly_{PARAMETER}_lat{lat_a}-{lat_b}_lon{lon_a}-{lon_b}_{start}-{end}.json"
    )


def fetch_tile(lat_a: int, lat_b: int, lon_a: int, lon_b: int, start: str, end: str) -> dict:
    path = tile_path(lat_a, lat_b, lon_a, lon_b, start, end)
    params = {
        "parameters": PARAMETER,
        "community": COMMUNITY,
        "latitude-min": str(lat_a),
        "latitude-max": str(lat_b),
        "longitude-min": str(lon_a),
        "longitude-max": str(lon_b),
        "start": start,
        "end": end,
        "format": "JSON",
    }
    request_url = requests.Request("GET", MONTHLY_URL, params=params).prepare().url
    if path.exists() and path.stat().st_size > 200:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("type") == "FeatureCollection" and payload.get("features"):
            raw = path.read_bytes()
            print(f"reuse {path.name} features={len(payload['features'])}")
            return {
                "path": path,
                "url": request_url,
                "params": params,
                "http_status": 200,
                "reused_existing_file": True,
                "bytes": len(raw),
                "sha256": sha256(raw),
                "feature_count": len(payload["features"]),
                "header": payload.get("header"),
                "messages": payload.get("messages"),
                "parameters": payload.get("parameters"),
            }

    time.sleep(REQUEST_PAUSE_SECONDS)
    started = time.perf_counter()
    response = get_json(MONTHLY_URL, params)
    elapsed = round(time.perf_counter() - started, 2)
    record = {
        "path": path,
        "url": response.url,
        "params": params,
        "http_status": response.status_code,
        "reused_existing_file": False,
        "bytes": len(response.content),
        "elapsed_seconds": elapsed,
    }
    if response.status_code != 200:
        error_path = RAW_POWER / "monthly_errors" / f"{path.stem}_http{response.status_code}.txt"
        save_text(error_path, response.text[:20000])
        record["error_file"] = str(error_path.relative_to(ROOT)).replace("\\", "/")
        record["error_excerpt"] = response.text[:1000]
        record["success"] = False
        return record

    # Keep the server body unchanged.
    save_bytes(path, response.content)
    payload = json.loads(response.content)
    record.update(
        {
            "success": True,
            "sha256": sha256(response.content),
            "feature_count": len(payload.get("features") or []),
            "header": payload.get("header"),
            "messages": payload.get("messages"),
            "parameters": payload.get("parameters"),
        }
    )
    print(f"saved {path.name} HTTP {response.status_code} features={record['feature_count']} bytes={record['bytes']}")
    return record


def decimal_or_blank(value: object) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, Decimal):
        return format(value, "f")
    return str(value)


def parse_month_key(key: str) -> tuple[int, int] | None:
    if len(key) != 6 or not key.isdigit():
        return None
    year = int(key[:4])
    month = int(key[4:])
    if 1 <= month <= 12:
        return year, month
    return None


def is_fill(value: Decimal, fill_value: Decimal) -> bool:
    return value == fill_value


def load_tile_records(manifest_item: dict) -> tuple[list[dict], dict]:
    path = manifest_item["path"]
    payload = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    header = payload.get("header") or {}
    parameter_meta = (payload.get("parameters") or {}).get(PARAMETER) or {}
    fill_raw = header.get("fill_value")
    units = parameter_meta.get("units")
    long_name = parameter_meta.get("longname")
    if fill_raw is None or not units or not long_name:
        raise RuntimeError(f"{path.name} is missing fill value, units, or long name. No values were guessed.")
    fill_value = Decimal(str(fill_raw))
    sources = header.get("sources") or []
    source_label = "|".join(str(item) for item in sources)
    info = {
        "units": units,
        "long_name": long_name,
        "fill_value": fill_value,
        "sources": source_label,
        "api_name": (header.get("api") or {}).get("name"),
        "api_version": (header.get("api") or {}).get("version"),
        "time_standard": header.get("time_standard"),
        "header_start": header.get("start"),
        "header_end": header.get("end"),
        "annual_key_count": 0,
        "monthly_key_count": 0,
    }
    records = []
    for feature in payload.get("features") or []:
        coordinates = (feature.get("geometry") or {}).get("coordinates") or []
        if len(coordinates) < 2:
            raise RuntimeError(f"{path.name} contains a feature without longitude and latitude.")
        longitude = canonical_coord(Decimal(str(coordinates[0])))
        latitude = canonical_coord(Decimal(str(coordinates[1])))
        elevation = canonical_coord(Decimal(str(coordinates[2]))) if len(coordinates) >= 3 else None
        series = ((feature.get("properties") or {}).get("parameter") or {}).get(PARAMETER)
        if not isinstance(series, dict):
            raise RuntimeError(f"{path.name} is missing {PARAMETER} for {latitude}, {longitude}.")
        for key, raw_value in series.items():
            parsed = parse_month_key(str(key))
            if parsed is None:
                if str(key).endswith("13"):
                    info["annual_key_count"] += 1
                else:
                    info.setdefault("unexpected_keys", []).append(str(key))
                continue
            info["monthly_key_count"] += 1
            year, month = parsed
            value = raw_value if isinstance(raw_value, Decimal) else Decimal(str(raw_value))
            records.append(
                {
                    "latitude": latitude,
                    "longitude": longitude,
                    "elevation": elevation,
                    "year": year,
                    "month": month,
                    "value": None if is_fill(value, fill_value) else value,
                    "units": units,
                    "long_name": long_name,
                    "sources": source_label,
                    "time_standard": info["time_standard"] or "",
                    "api_name": info["api_name"] or "",
                    "api_version": info["api_version"] or "",
                    "request_file": path.name,
                }
            )
    return records, info


def canonical_coord(value: Decimal) -> Decimal:
    """Keep API precision without letting 67.5 and 67.50 become two cells."""
    return Decimal(format(value, "f")).normalize()


def cell_id(latitude: Decimal, longitude: Decimal) -> str:
    return f"PWR_{format(latitude, 'f')}_{format(longitude, 'f')}"


def month_tuple_to_key(year: int, month: int) -> str:
    return f"{year:04d}{month:02d}"


def next_month(year: int, month: int) -> tuple[int, int]:
    if month == 12:
        return year + 1, 1
    return year, month + 1


def longest_complete_run(months: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not months:
        return []
    ordered = sorted(set(months))
    runs: list[list[tuple[int, int]]] = []
    current = [ordered[0]]
    for year, month in ordered[1:]:
        if (year, month) == next_month(*current[-1]):
            current.append((year, month))
        else:
            runs.append(current)
            current = [(year, month)]
    runs.append(current)
    # Longest run. If two runs have the same length, keep the earlier one.
    runs.sort(key=lambda run: (-len(run), run[0][0] * 12 + run[0][1]))
    return runs[0]


def observed_spacing(values: list[Decimal]) -> list[str]:
    unique = sorted(set(values))
    gaps = []
    for left, right in zip(unique, unique[1:]):
        gaps.append(format((right - left).normalize(), "f"))
    return sorted(set(gaps))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_tables(tile_records: list[dict], polygons, boundary_id: str) -> dict:
    cells: dict[str, dict] = {}
    outside = []
    conflicts = []
    identical_duplicates = 0
    file_meta = []
    # Group first, then test the boundary once per cell centre.
    grouped: dict[str, dict] = {}

    for item in tile_records:
        records, info = load_tile_records(item)
        file_meta.append({"file": item["path"].name, **{k: (str(v) if isinstance(v, Decimal) else v) for k, v in info.items()}})
        for record in records:
            identifier = cell_id(record["latitude"], record["longitude"])
            bucket = grouped.setdefault(
                identifier,
                {
                    "power_cell_id": identifier,
                    "latitude": record["latitude"],
                    "longitude": record["longitude"],
                    "elevation": record["elevation"],
                    "months": {},
                },
            )
            if record["elevation"] != bucket["elevation"]:
                conflicts.append(
                    {
                        "power_cell_id": identifier,
                        "field": "api_geometry_elevation",
                        "first": decimal_or_blank(bucket["elevation"]),
                        "second": decimal_or_blank(record["elevation"]),
                    }
                )
            stamp = (record["year"], record["month"])
            existing = bucket["months"].get(stamp)
            if existing is not None:
                if existing["value"] != record["value"] or existing["sources"] != record["sources"]:
                    conflicts.append(
                        {
                            "power_cell_id": identifier,
                            "year": record["year"],
                            "month": record["month"],
                            "first_value": decimal_or_blank(existing["value"]),
                            "second_value": decimal_or_blank(record["value"]),
                            "first_sources": existing["sources"],
                            "second_sources": record["sources"],
                        }
                    )
                else:
                    identical_duplicates += 1
                continue
            bucket["months"][stamp] = record

    if conflicts:
        raise RuntimeError(
            "Overlapping API responses disagreed. Processed tables were not written. "
            f"First conflict: {conflicts[0]}"
        )

    for identifier, bucket in grouped.items():
        lon = float(bucket["longitude"])
        lat = float(bucket["latitude"])
        if not polygon_contains(polygons, lon, lat):
            outside.append(
                {
                    "power_cell_id": identifier,
                    "latitude": format(bucket["latitude"], "f"),
                    "longitude": format(bucket["longitude"], "f"),
                }
            )
            continue
        cells[identifier] = bucket

    if not cells:
        raise RuntimeError("No NASA POWER cell centres fell inside the Pakistan boundary.")

    month_sets = [set(cell["months"]) for cell in cells.values()]
    common = set.intersection(*month_sets) if month_sets else set()
    complete = []
    excluded_incomplete = []
    for stamp in sorted(common):
        values = [cells[identifier]["months"][stamp]["value"] for identifier in cells]
        if all(value is not None for value in values):
            complete.append(stamp)
        else:
            excluded_incomplete.append(
                {
                    "year": stamp[0],
                    "month": stamp[1],
                    "cells_with_fill": sum(value is None for value in values),
                    "cells": len(values),
                }
            )
    # Months present for only some cells are also incomplete.
    all_stamps = set().union(*month_sets)
    for stamp in sorted(all_stamps - common):
        present = sum(stamp in cell["months"] and cell["months"][stamp]["value"] is not None for cell in cells.values())
        excluded_incomplete.append(
            {
                "year": stamp[0],
                "month": stamp[1],
                "cells_with_value": present,
                "cells": len(cells),
                "reason": "not returned for every in-country cell",
            }
        )
    chosen = longest_complete_run(complete)
    if not chosen:
        raise RuntimeError(
            "The API returned no month that is populated for every Pakistan cell. "
            "No monthly values were invented."
        )
    chosen_set = set(chosen)

    monthly_rows = []
    inventory_rows = []
    for identifier in sorted(cells, key=lambda item: (cells[item]["latitude"], cells[item]["longitude"])):
        cell = cells[identifier]
        selected = [cell["months"][stamp] for stamp in chosen if stamp in cell["months"]]
        elevation = decimal_or_blank(cell["elevation"])
        inventory_rows.append(
            {
                "power_cell_id": identifier,
                "latitude": format(cell["latitude"], "f"),
                "longitude": format(cell["longitude"], "f"),
                "api_geometry_elevation": elevation,
                "native_grid_spacing_deg": "",
                "observation_count": len(selected),
                "missing_count": 0,
                "start_date": f"{chosen[0][0]:04d}-{chosen[0][1]:02d}-01",
                "end_date": f"{chosen[-1][0]:04d}-{chosen[-1][1]:02d}-01",
                "parameter": PARAMETER,
                "units": selected[0]["units"],
                "boundary_id": boundary_id,
            }
        )
        for record in selected:
            if (record["year"], record["month"]) not in chosen_set:
                continue
            monthly_rows.append(
                {
                    "power_cell_id": identifier,
                    "latitude": format(cell["latitude"], "f"),
                    "longitude": format(cell["longitude"], "f"),
                    "date": f"{record['year']:04d}-{record['month']:02d}-01",
                    "year": record["year"],
                    "month": record["month"],
                    "allsky_sfc_sw_dwn": format(record["value"], "f"),
                    "units": record["units"],
                    "parameter": PARAMETER,
                    "long_name": record["long_name"],
                    "sources": record["sources"],
                    "time_standard": record["time_standard"],
                    "api_name": record["api_name"],
                    "api_version": record["api_version"],
                    "community": COMMUNITY,
                }
            )

    latitudes = [cell["latitude"] for cell in cells.values()]
    longitudes = [cell["longitude"] for cell in cells.values()]
    spacing = {
        "latitude_gaps_deg": observed_spacing(latitudes),
        "longitude_gaps_deg": observed_spacing(longitudes),
    }
    # A single row of cells has no gap on that axis. Every gap that exists must be 1 degree.
    lat_ok = all(gap == "1" for gap in spacing["latitude_gaps_deg"])
    lon_ok = all(gap == "1" for gap in spacing["longitude_gaps_deg"])
    spacing_value = "1" if lat_ok and lon_ok else ""
    for row in inventory_rows:
        row["native_grid_spacing_deg"] = spacing_value

    values = [Decimal(row["allsky_sfc_sw_dwn"]) for row in monthly_rows]
    return {
        "monthly_rows": monthly_rows,
        "inventory_rows": inventory_rows,
        "outside_cells": outside,
        "identical_duplicate_observations": identical_duplicates,
        "excluded_incomplete_months": excluded_incomplete,
        "chosen_months": [month_tuple_to_key(*stamp) for stamp in chosen],
        "spacing": spacing,
        "uniform_one_degree": bool(lat_ok and lon_ok),
        "value_min": format(min(values), "f"),
        "value_max": format(max(values), "f"),
        "file_meta": file_meta,
        "latitude_min": format(min(latitudes), "f"),
        "latitude_max": format(max(latitudes), "f"),
        "longitude_min": format(min(longitudes), "f"),
        "longitude_max": format(max(longitudes), "f"),
    }


def validate(tables: dict, polygons, bbox: dict) -> dict:
    monthly = tables["monthly_rows"]
    inventory = tables["inventory_rows"]
    pair_counts = defaultdict(int)
    inventory_ids = []
    for row in inventory:
        inventory_ids.append(row["power_cell_id"])
    monthly_ids = set()
    units = set()
    sources = set()
    blank_values = 0
    out_of_polygon = []
    suspicious = []
    for row in monthly:
        pair_counts[(row["power_cell_id"], row["year"], row["month"])] += 1
        monthly_ids.add(row["power_cell_id"])
        units.add(row["units"])
        sources.add(row["sources"])
        if row["allsky_sfc_sw_dwn"] == "":
            blank_values += 1
        else:
            value = Decimal(row["allsky_sfc_sw_dwn"])
            if value <= 0 or value > 15:
                suspicious.append({"power_cell_id": row["power_cell_id"], "date": row["date"], "value": row["allsky_sfc_sw_dwn"]})
    # The boundary test is a property of the cell centre, not of each month.
    for row in inventory:
        if not polygon_contains(polygons, float(row["longitude"]), float(row["latitude"])):
            out_of_polygon.append(row["power_cell_id"])
    duplicate_pairs = [key for key, count in pair_counts.items() if count > 1]
    duplicate_ids = [identifier for identifier in inventory_ids if inventory_ids.count(identifier) > 1]
    expected_rows = len(inventory) * len(tables["chosen_months"])
    counts_match = (
        len(monthly) == expected_rows
        and monthly_ids == set(inventory_ids)
        and not duplicate_pairs
        and not duplicate_ids
        and blank_values == 0
        and not out_of_polygon
    )
    return {
        "monthly_row_count": len(monthly),
        "unique_power_cells": len(inventory),
        "month_count": len(tables["chosen_months"]),
        "expected_rows_if_complete": expected_rows,
        "counts_match": counts_match,
        "duplicate_cell_month_pairs": len(duplicate_pairs),
        "duplicate_inventory_ids": len(set(duplicate_ids)),
        "blank_solar_values_in_published_period": blank_values,
        "points_failing_boundary_test": len(set(out_of_polygon)),
        "units": sorted(units),
        "sources": sorted(sources),
        "suspicious_value_count": len(suspicious),
        "suspicious_values_sample": suspicious[:10],
        "outside_cell_count": len(tables["outside_cells"]),
        "identical_duplicate_observations_collapsed": tables["identical_duplicate_observations"],
        "uniform_one_degree_spacing": tables["uniform_one_degree"],
        "spacing": tables["spacing"],
        "latitude_min": tables["latitude_min"],
        "latitude_max": tables["latitude_max"],
        "longitude_min": tables["longitude_min"],
        "longitude_max": tables["longitude_max"],
        "boundary_bbox": bbox,
        "value_min": tables["value_min"],
        "value_max": tables["value_max"],
        "start_date": inventory[0]["start_date"] if inventory else "",
        "end_date": inventory[0]["end_date"] if inventory else "",
        "passed": bool(
            counts_match
            and tables["uniform_one_degree"]
            and len(suspicious) == 0
            and units == {"kW-hr/m^2/day"}
        ),
    }


def write_report(
    boundary: dict,
    bbox: dict,
    manifest: list[dict],
    tables: dict,
    checks: dict,
    properties: dict,
    retrieved_at: str,
) -> None:
    metadata = boundary["metadata"]
    meta_rel = str(boundary["metadata_path"].relative_to(ROOT)).replace("\\", "/")
    geo_rel = str(boundary["geojson_path"].relative_to(ROOT)).replace("\\", "/")
    start_key = tables["chosen_months"][0]
    end_key = tables["chosen_months"][-1]
    start_label = f"{start_key[:4]}-{start_key[4:]}-01"
    end_label = f"{end_key[:4]}-{end_key[4:]}-01"
    excluded = tables["excluded_incomplete_months"]
    excluded_labels = [
        f"{item['year']:04d}-{item['month']:02d}"
        for item in excluded
    ]
    request_rows = []
    for item in manifest:
        request_rows.append(
            f"| `{item['path'].name}` | {item.get('http_status')} | {item.get('feature_count')} | "
            f"{item.get('reused_existing_file')} | {(item.get('header') or {}).get('sources')} |"
        )
    units = ", ".join(checks["units"])
    sources = ", ".join(checks["sources"])
    api_versions = sorted({
        ((item.get("header") or {}).get("api") or {}).get("version")
        for item in manifest
    })
    messages = []
    for item in manifest:
        for message in item.get("messages") or []:
            if message not in messages:
                messages.append(message)
    message_text = "; ".join(messages) if messages else "None."
    later_header_ends = sorted({
        str((item.get("header") or {}).get("end"))
        for item in manifest
        if str((item.get("params") or {}).get("start")) == "2001"
    })
    if excluded_labels:
        coverage_limit = (
            "Months that were not populated for every in-country cell were left out of the published table. "
            "They are listed in the validation section. Missing months were not filled in."
        )
    else:
        coverage_limit = (
            f"The 2001–2026 response header records an end date of {', '.join(later_header_ends)}, "
            f"while the monthly keys in those files stop at {end_key}. "
            "The regional bodies contained no `-999` monthly values, so months named by the header but absent from the series were not invented."
        )
    boundary_name = properties.get("shapeName") or metadata.get("boundaryName")
    text = f"""# Data collection report — NASA POWER monthly irradiance

**Collected:** {retrieved_at}
**Study area:** Pakistan, clipped to cell centres inside the saved national boundary.
**What this file is:** counts from the files written by `src/solar_site/collect_nasa_power_monthly.py`. It is not a 0.1° screening grid, and it is not an elevation, land-cover, or road layer.

## Result

| Quantity | Count |
| --- | ---: |
| Unique NASA POWER cells inside Pakistan | {checks["unique_power_cells"]} |
| Months in the published common period | {checks["month_count"]} |
| Monthly observations (`solar_monthly.csv`) | {checks["monthly_row_count"]} |
| API cell centres outside the boundary, excluded | {checks["outside_cell_count"]} |
| Duplicate cell-month rows in the published file | {checks["duplicate_cell_month_pairs"]} |
| Missing solar values inside the published period | {checks["blank_solar_values_in_published_period"]} |

The {checks["monthly_row_count"]} monthly rows are repeated observations of {checks["unique_power_cells"]} coarse cells. They are not {checks["monthly_row_count"]} candidate sites.

Published period: **{start_label}** through **{end_label}**.
Observed value range: **{checks["value_min"]}** to **{checks["value_max"]}** {units}.
Cell-centre bounds: latitude {checks["latitude_min"]} to {checks["latitude_max"]}, longitude {checks["longitude_min"]} to {checks["longitude_max"]}.

## Endpoint and request

| Item | Value |
| --- | --- |
| Service | NASA POWER Monthly and Annual API |
| Endpoint | `{MONTHLY_URL}` |
| Community | `{COMMUNITY}` |
| Parameter | `{PARAMETER}` |
| Long name | All Sky Surface Shortwave Downward Irradiance |
| Format | JSON FeatureCollection, saved without editing |
| API version returned | {", ".join(str(v) for v in api_versions)} |
| Credentials | None. The public API accepted the requests without a key. |

Regional calls are limited to one parameter. A 10° by 10° box is the request size used here, because a test request of that size returned 100 native cells. Pakistan does not fit in one such box, so the boundary extent was split into abutting integer-degree tiles. The API includes a cell when `min <= centre < max`, so shared edges are not requested twice.

Time windows, chosen so each saved response carries one source label:

- 1984–2000
- 2001–2026

API messages: {message_text}

| Raw response | HTTP | Features | Reused file | Sources in header |
| --- | ---: | ---: | --- | --- |
{chr(10).join(request_rows)}

Raw responses: `data/raw/nasa_power/monthly/`. The Phase 1 climatology sample was not overwritten.

## Grid

The cell centres are the coordinates returned by the API. Neighbouring in-country centres are 1 degree apart in latitude and 1 degree apart in longitude. That is the native solar spacing for this parameter. No 0.1° lattice was created, and no irradiance value was interpolated or copied onto a finer cell.

A `True` value in the reused column means this run read a JSON file already saved in `data/raw/nasa_power/monthly/` instead of calling the API again. Those files are the unmodified regional responses from this collection. They are not the Phase 1 climatology sample.

## Boundary

| Item | Value |
| --- | --- |
| Source | geoBoundaries gbOpen Pakistan ADM0 |
| Name | {boundary_name} |
| Boundary ID | {metadata.get("boundaryID")} |
| Boundary year represented | {metadata.get("boundaryYearRepresented")} |
| Source named by geoBoundaries | {metadata.get("boundarySource")} |
| License | {metadata.get("boundaryLicense")} |
| Build date | {metadata.get("buildDate")} |
| Metadata | `{meta_rel}` |
| Geometry | `{geo_rel}` ({boundary["bytes"]} bytes, SHA-256 `{boundary["sha256"]}`) |
| Vertices | {bbox["vertex_count"]} |
| Geometry bbox | latitude {bbox["latitude_min"]:.4f} to {bbox["latitude_max"]:.4f}, longitude {bbox["longitude_min"]:.4f} to {bbox["longitude_max"]:.4f} |

A cell is kept only when its API centre is inside this polygon, including islands and excluding holes. Cells that overlap the border but whose centre is outside are excluded. The outline follows this 2017 OpenStreetMap-derived boundary, including whichever disputed edges that file draws. It is a screening outline, not a legal determination.

The Geofabrik file `data/raw/osm/pakistan.poly` was not used. The project already records that file as an extract outline rather than the analysis boundary.

## Columns

### `data/processed/solar_monthly.csv`

One row is one native POWER cell for one calendar month.

| Column | Meaning |
| --- | --- |
| `power_cell_id` | Stable id `PWR_<latitude>_<longitude>` from the API centre |
| `latitude`, `longitude` | API cell centre, decimal degrees, WGS84 |
| `date` | First day of the month, `YYYY-MM-01`. This labels the monthly mean. It is not a daily observation |
| `year`, `month` | Calendar year and month of that mean |
| `allsky_sfc_sw_dwn` | Monthly mean all-sky surface shortwave downward irradiance |
| `units` | Copied from the response: `{units}` |
| `parameter` | `{PARAMETER}` |
| `long_name` | Copied from the response |
| `sources` | Source list on the response that contained the month |
| `time_standard` | Copied from the response header |
| `api_name`, `api_version` | Copied from the response header |
| `community` | `{COMMUNITY}` |

### `data/processed/power_cell_inventory.csv`

One row is one unique cell. Monthly values are not repeated here.

| Column | Meaning |
| --- | --- |
| `power_cell_id`, `latitude`, `longitude` | Same identity as the monthly file |
| `api_geometry_elevation` | Third GeoJSON coordinate, stored as returned. The parameter block does not give this coordinate a unit, so none is assigned here. It is not an SRTM elevation |
| `native_grid_spacing_deg` | Spacing measured between the saved centres |
| `observation_count`, `missing_count` | Months published for the cell, and missing months inside that period |
| `start_date`, `end_date` | Common period |
| `parameter`, `units` | Same measurement as the monthly file |
| `boundary_id` | Boundary used to keep the centre |

`data/processed/locations.csv` was not created. In the project plan that name is reserved for a later 0.1° screening table. Putting these 1° cells in that file would make the coarse solar grid look like the screening inventory.

## Validation

| Check | Result |
| --- | --- |
| Monthly rows equal cells × months | {checks["counts_match"]} ({checks["monthly_row_count"]} vs {checks["expected_rows_if_complete"]}) |
| Duplicate `(power_cell_id, year, month)` | {checks["duplicate_cell_month_pairs"]} |
| Duplicate inventory ids | {checks["duplicate_inventory_ids"]} |
| Missing values inside the published period | {checks["blank_solar_values_in_published_period"]} |
| Centres inside the boundary | failures: {checks["points_failing_boundary_test"]} |
| Units | {units} |
| Spacing is 1° in both axes | {checks["uniform_one_degree_spacing"]} |
| Values ≤ 0 or > 15 {units} | {checks["suspicious_value_count"]} |
| HTTP errors | {sum(1 for item in manifest if item.get("http_status") != 200)} |
| Identical overlapping observations collapsed | {checks["identical_duplicate_observations_collapsed"]} |

Fill value in the responses: `-999`. Annual keys (`YYYY13`) are in the raw JSON and are not rows in the monthly table.

Months requested but left out of the published period, because they were not populated for every in-country cell: {", ".join(excluded_labels) if excluded_labels else "none"}.

Validation detail: `data/processed/nasa_power_monthly_validation.json`.

## Limitations

- The solar measurement lives on about a 1° cell. A location inside that cell does not have its own irradiance measurement in this table.
- The series changes archive at January 2001. Responses for 1984–2000 name `SRB`. Responses for 2001–2026 name `SYN1DEG`. The two archives are both `ALLSKY_SFC_SW_DWN`, but they are not one instrument record.
- {coverage_limit}
- NASA can revise the most recent months. This file keeps the values returned on the collection date.
- The boundary year is 2017. Coastline, islands, and disputed edges are those of the geoBoundaries file.
- A 1° cell whose centre is inside Pakistan still covers ground outside the border, and the reverse is also true.
- No SRTM, WorldCover, or OSM road geometries were collected for this table.
- This inventory is the native POWER location list. It is not the 2,000-location screening grid described in `PROJECT_CONTEXT.md`.

## Attribution

NASA POWER referencing guidance (https://power.larc.nasa.gov/docs/referencing/), retrieved with these data:

> The data was obtained from National Aeronautics and Space Administration (NASA) Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project funded through the NASA Earth Science Division.

Service: POWER Monthly and Annual API, version {", ".join(str(v) for v in api_versions)}. Accessed {retrieved_at}. Parameter `{PARAMETER}`, community `{COMMUNITY}`.

Boundary: geoBoundaries, {metadata.get("boundaryID")}, © geoBoundaries and the named source data. License: {metadata.get("boundaryLicense")}. Source: {metadata.get("boundarySource")}. OpenStreetMap contributors retain the ODbL attribution on the boundary geometry.

## Reproduction

```text
.venv\\Scripts\\python.exe src\\solar_site\\collect_nasa_power_monthly.py
```

The script reads raw files that are already present and does not replace `data/raw/nasa_power/power_climatology_regional_sample.json`.
"""
    save_text(REPORT_PATH, text)


def main() -> int:
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print("boundary")
    boundary = download_boundary()
    polygons, properties = load_polygons(boundary["geojson_path"])
    bbox = boundary_bbox(polygons)
    interior = polygon_contains(polygons, 70.0, 30.0)
    ocean = polygon_contains(polygons, 67.0, 22.0)
    print(f"bbox {bbox} interior_30N_70E={interior} ocean_22N_67E={ocean}")
    if not interior or ocean:
        raise RuntimeError(
            "The Pakistan polygon failed a sanity check "
            f"(30N, 70E inside={interior}; 22N, 67E inside={ocean}). "
            "POWER was not requested and no points were invented."
        )

    tiles = covering_tiles(bbox)
    print(f"tiles {tiles}")
    manifest = []
    failures = []
    for lat_a, lat_b, lon_a, lon_b in tiles:
        for start, end in TIME_WINDOWS:
            item = fetch_tile(lat_a, lat_b, lon_a, lon_b, start, end)
            manifest.append(item)
            if item.get("http_status") != 200 or not item.get("feature_count"):
                failures.append(item)

    manifest_public = []
    for item in manifest:
        copied = dict(item)
        copied["path"] = str(item["path"].relative_to(ROOT)).replace("\\", "/")
        manifest_public.append(copied)
    save_text(RAW_POWER / "monthly_request_manifest.json", json.dumps(
        {"retrieved_at_utc": retrieved_at, "requests": manifest_public},
        indent=2,
    ))

    if failures:
        first = failures[0]
        raise RuntimeError(
            "A NASA POWER regional request failed. Processed tables were not written. "
            f"HTTP {first.get('http_status')} for {first.get('url')}. "
            f"Excerpt: {first.get('error_excerpt', '')[:400]}"
        )

    boundary_id = boundary["metadata"].get("boundaryID") or ""
    tables = build_tables(manifest, polygons, boundary_id)
    checks = validate(tables, polygons, bbox)
    monthly_fields = [
        "power_cell_id", "latitude", "longitude", "date", "year", "month",
        "allsky_sfc_sw_dwn", "units", "parameter", "long_name", "sources",
        "time_standard", "api_name", "api_version", "community",
    ]
    inventory_fields = [
        "power_cell_id", "latitude", "longitude", "api_geometry_elevation",
        "native_grid_spacing_deg", "observation_count", "missing_count",
        "start_date", "end_date", "parameter", "units", "boundary_id",
    ]
    write_csv(PROCESSED / "solar_monthly.csv", monthly_fields, tables["monthly_rows"])
    write_csv(PROCESSED / "power_cell_inventory.csv", inventory_fields, tables["inventory_rows"])
    validation_public = {
        "retrieved_at_utc": retrieved_at,
        "checks": checks,
        "chosen_month_start": tables["chosen_months"][0],
        "chosen_month_end": tables["chosen_months"][-1],
        "chosen_month_count": len(tables["chosen_months"]),
        "excluded_incomplete_months": tables["excluded_incomplete_months"],
        "outside_cells": tables["outside_cells"],
        "file_meta": tables["file_meta"],
        "boundary": {
            "id": boundary_id,
            "sha256": boundary["sha256"],
            "bytes": boundary["bytes"],
            "bbox": bbox,
        },
    }
    save_text(PROCESSED / "nasa_power_monthly_validation.json", json.dumps(validation_public, indent=2))
    write_report(boundary, bbox, manifest, tables, checks, properties, retrieved_at)
    print(json.dumps({
        "unique_cells": checks["unique_power_cells"],
        "monthly_rows": checks["monthly_row_count"],
        "months": checks["month_count"],
        "start": checks["start_date"],
        "end": checks["end_date"],
        "passed": checks["passed"],
        "outside": checks["outside_cell_count"],
    }, indent=2))
    return 0 if checks["passed"] else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
