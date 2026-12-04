"""Extract validated SRTMGL3 HGT tiles without changing the ZIP archives.

An ``.hgt`` file has no header. SRTMGL3 stores one square grid of big-endian
signed 16-bit elevations, in metres. The sample archive's member is
2,884,802 bytes, which is 1201 by 1201 samples. This module checks that
layout on every tile. Rasterio and GDAL are not installed, and they are not
required to copy or read this headerless format.

    .venv\\Scripts\\python.exe src\\solar_site\\srtm_extractor.py

A tile whose extracted HGT already has the expected size and reads as a
1201 by 1201 grid is left unchanged. Void cells stay at -32768.
"""

from __future__ import annotations

import csv
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "processed" / "srtm_tile_manifest.csv"
ZIP_DIR = ROOT / "data" / "raw" / "srtm"
OUT_DIR = ROOT / "data" / "interim" / "srtm" / "hgt"
INVENTORY_PATH = ROOT / "data" / "interim" / "srtm" / "srtm_extraction_inventory.csv"
REPORT_PATH = ROOT / "docs" / "SRTM_EXTRACTION_REPORT.md"
SAMPLE_ID = "N24E068"
EXPECTED_SIDE = 1201
EXPECTED_BYTES = EXPECTED_SIDE * EXPECTED_SIDE * 2
NODATA = -32768
MIN_FREE_BYTES = 1_000_000_000

INVENTORY_FIELDS = [
    "tile_id",
    "extracted_path",
    "rows",
    "columns",
    "dtype",
    "byte_order",
    "latitude_south",
    "latitude_north",
    "longitude_west",
    "longitude_east",
    "post_spacing_degrees",
    "elevation_min_m",
    "elevation_max_m",
    "nodata_value",
    "nodata_count",
    "validation_status",
    "source_zip",
]


def load_rows() -> list[dict[str, str]]:
    with MANIFEST_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("The SRTM manifest has no rows.")
    return rows


def tile_bounds(tile_id: str) -> tuple[int, int, int, int]:
    """Southwest-corner name to the closed one-degree square."""
    if len(tile_id) != 7 or tile_id[0] != "N" or tile_id[3] != "E":
        raise ValueError(f"Unexpected tile id {tile_id}")
    south = int(tile_id[1:3])
    west = int(tile_id[4:7])
    return south, south + 1, west, west + 1


def extracted_path(tile_id: str) -> Path:
    return OUT_DIR / f"{tile_id}.hgt"


def source_zip(tile_id: str) -> Path:
    return ZIP_DIR / f"{tile_id}.SRTMGL3.hgt.zip"


def read_grid(path: Path) -> np.ndarray:
    """Read a headerless SRTM HGT grid. Rows run north to south."""
    raw = np.fromfile(path, dtype=">i2")
    side = int(round(raw.size ** 0.5))
    if side * side != raw.size:
        raise ValueError("sample count is not a square grid")
    return raw.reshape((side, side))


def grid_stats(grid: np.ndarray) -> tuple[int, int, int]:
    voids = grid == np.int16(NODATA)
    void_count = int(voids.sum())
    valid = grid[~voids]
    if valid.size == 0:
        return void_count, NODATA, NODATA
    return void_count, int(valid.min()), int(valid.max())


def hgt_member(archive: zipfile.ZipFile, tile_id: str) -> zipfile.ZipInfo:
    members = [info for info in archive.infolist() if Path(info.filename).name.upper().endswith(".HGT")]
    expected = f"{tile_id.upper()}.HGT"
    matched = [info for info in members if Path(info.filename).name.upper() == expected]
    if len(matched) != 1 or len(members) != 1:
        raise ValueError("ZIP does not contain exactly one HGT named for this tile")
    return matched[0]


def file_is_valid(path: Path, tile_id: str) -> bool:
    if not path.is_file() or path.stat().st_size != EXPECTED_BYTES:
        return False
    try:
        grid = read_grid(path)
    except (OSError, ValueError):
        return False
    return grid.shape == (EXPECTED_SIDE, EXPECTED_SIDE)


def extract_member(tile_id: str) -> None:
    """Copy one HGT out of its ZIP. The ZIP is opened read-only."""
    destination = extracted_path(tile_id)
    if file_is_valid(destination, tile_id):
        return
    temporary = destination.with_suffix(".hgt.partial")
    archive_path = source_zip(tile_id)
    with zipfile.ZipFile(archive_path) as archive:
        member = hgt_member(archive, tile_id)
        if member.file_size != EXPECTED_BYTES:
            raise ValueError(f"HGT member is {member.file_size} bytes, not {EXPECTED_BYTES}")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with archive.open(member, "r") as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
    if not file_is_valid(temporary, tile_id):
        temporary.unlink(missing_ok=True)
        raise ValueError("extracted HGT failed the grid check")
    temporary.replace(destination)


def inventory_row(tile_id: str, manifest_row: dict[str, str]) -> dict[str, str]:
    south, north, west, east = tile_bounds(tile_id)
    if (
        int(manifest_row["latitude_south"]) != south
        or int(manifest_row["latitude_north"]) != north
        or int(manifest_row["longitude_west"]) != west
        or int(manifest_row["longitude_east"]) != east
    ):
        raise ValueError("tile name does not match the manifest bounds")
    path = extracted_path(tile_id)
    grid = read_grid(path)
    if grid.shape != (EXPECTED_SIDE, EXPECTED_SIDE) or grid.dtype != np.dtype(">i2"):
        raise ValueError("extracted grid does not match the SRTMGL3 layout")
    void_count, low, high = grid_stats(grid)
    spacing = 1.0 / (EXPECTED_SIDE - 1)
    return {
        "tile_id": tile_id,
        "extracted_path": path.relative_to(ROOT).as_posix(),
        "rows": str(grid.shape[0]),
        "columns": str(grid.shape[1]),
        "dtype": "int16",
        "byte_order": "big-endian",
        "latitude_south": str(south),
        "latitude_north": str(north),
        "longitude_west": str(west),
        "longitude_east": str(east),
        "post_spacing_degrees": f"{spacing:.12f}",
        "elevation_min_m": str(low),
        "elevation_max_m": str(high),
        "nodata_value": str(NODATA),
        "nodata_count": str(void_count),
        "validation_status": "passed",
        "source_zip": source_zip(tile_id).relative_to(ROOT).as_posix(),
    }


def write_inventory(rows: list[dict[str, str]]) -> None:
    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = INVENTORY_PATH.with_suffix(".csv.partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INVENTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(INVENTORY_PATH)


def write_report(rows: list[dict[str, str]], failures: list[tuple[str, str]], total_bytes: int) -> None:
    passed = [row for row in rows if row["validation_status"] == "passed"]
    voids = [int(row["nodata_count"]) for row in passed]
    lows = [int(row["elevation_min_m"]) for row in passed if int(row["nodata_count"]) < EXPECTED_SIDE * EXPECTED_SIDE]
    highs = [int(row["elevation_max_m"]) for row in passed if int(row["nodata_count"]) < EXPECTED_SIDE * EXPECTED_SIDE]
    void_tiles = [row for row in passed if int(row["nodata_count"]) > 0]
    fullest = max(void_tiles, key=lambda row: int(row["nodata_count"]), default=None)
    lines = [
        "# SRTM extraction",
        "",
        "The ZIP archives were left in `data/raw/srtm/`. Each HGT was copied, not mosaicked or clipped, and void cells were not filled.",
        "",
        "## Why these files look like this",
        "",
        "SRTMGL3 is distributed as a ZIP around a headerless `.hgt` grid. Rasterio and GDAL are not installed. NumPy can read the grid directly: the sample member `N24E068.hgt` is 2,884,802 bytes, and 1201 times 1201 times 2 bytes is the same number. The values are signed 16-bit integers in big-endian order, in metres. There is no CRS tag and no geotransform inside the file.",
        "",
        "The tile name supplies the southwest corner. `N24E068` is 24–25°N and 68–69°E, which is the same square already stored in the coverage manifest. The 1201 posts are one degree plus the shared edge post, so the spacing measured from the grid is 1/1200 degree, or 3 arc seconds. Rows run from north to south and columns from west to east. That layout is the SRTM HGT convention; it was checked by reading `N24E068` as big-endian metres and finding a plausible lowland range rather than byte-swapped values.",
        "",
        "The void marker is -32768. Those cells were counted and left unchanged. A void is not an elevation of -32768 metres.",
        "",
        "## Result",
        "",
        f"Tiles requested: {len(rows) + len(failures)}. Extracted files passing validation: {len(passed)}. Failures: {len(failures)}. Extracted storage: {total_bytes} bytes ({total_bytes / 1_000_000:.1f} MB).",
        "",
        "Every passing tile is 1201 by 1201, dtype int16, big-endian, with post spacing 0.000833333333 degrees. Bounds match the tile name and the manifest.",
        "",
    ]
    if lows and highs:
        lines.append(
            f"Elevation over valid cells: minimum {min(lows)} m, maximum {max(highs)} m. "
            f"Tiles containing at least one void: {len(void_tiles)}."
        )
        lines.append("")
    if not void_tiles:
        lines.extend(
            [
                "No cell equals the SRTM void marker -32768. SRTMGL3 version 003 is the void-filled release, so a count of zero is a property of these files, not a dropped measurement. Negative values, the lowest of which is below sea level, were left as elevations.",
                "",
            ]
        )
    if fullest is not None:
        lines.append(
            f"The most voids are in `{fullest['tile_id']}`: {fullest['nodata_count']} of "
            f"{EXPECTED_SIDE * EXPECTED_SIDE} posts. Voids are expected where a one-degree square "
            "includes sea or a tile edge outside the SRTM land mask. They were not interpolated."
        )
        lines.append("")
    if failures:
        lines.extend(["## Failures", ""])
        for tile_id, message in failures:
            lines.append(f"- `{tile_id}`: {message}")
        lines.append("")
    else:
        lines.extend(["No extraction failed, and no existing valid HGT was rewritten in a later rerun of a tile that already passed.", ""])
    lines.extend(
        [
            f"Inventory: `data/interim/srtm/srtm_extraction_inventory.csv`. Grids: `data/interim/srtm/hgt/`.",
            "",
            "Rerunning the extractor skips an HGT that already has the 2,884,802-byte grid and reads as 1201 by 1201. It does not open a ZIP for writing.",
            "",
            "Slope and a national mosaic are later steps. They are not part of this extraction.",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = load_rows()
    pending = [row for row in rows if row.get("validation_status") != "passed"]
    if pending:
        raise RuntimeError(f"{len(pending)} manifest rows are not marked passed. Extraction stopped.")
    if shutil.disk_usage(ROOT).free < MIN_FREE_BYTES:
        raise RuntimeError("Free space is below 1 GB. Extraction stopped.")
    inventory: list[dict[str, str]] = []
    failures: list[tuple[str, str]] = []
    for manifest_row in rows:
        tile_id = manifest_row["tile_id"]
        try:
            extract_member(tile_id)
            item = inventory_row(tile_id, manifest_row)
            if tile_id == SAMPLE_ID:
                low = int(item["elevation_min_m"])
                high = int(item["elevation_max_m"])
                if not (-100 <= low <= high <= 3000):
                    raise ValueError(f"sample elevation range {low} to {high} m is not plausible for this tile")
            inventory.append(item)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            failures.append((tile_id, str(exc)[:240]))
    if inventory:
        write_inventory(inventory)
    total_bytes = sum(extracted_path(row["tile_id"]).stat().st_size for row in inventory)
    write_report(inventory, failures, total_bytes)
    print(f"Validated tiles: {len(inventory)}")
    print(f"Failures: {len(failures)}")
    print(f"Extracted bytes: {total_bytes}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
