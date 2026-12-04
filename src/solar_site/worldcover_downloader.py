"""Download the 20 approved ESA WorldCover 2021 v200 Map tiles.

The tile list and the public HTTPS URLs come from the acquisition inventory.
A file that already validates is not downloaded again. An interrupted file is
continued with an HTTP range request. The COGs are not reprojected, clipped,
or mosaicked.

    .venv\\Scripts\\python.exe src\\solar_site\\worldcover_downloader.py

Run the same command again to resume. No account and no credential are used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests
import rasterio
from rasterio.windows import Window


ROOT = Path(__file__).resolve().parents[2]
SOURCE_INVENTORY = ROOT / "data" / "processed" / "worldcover_tile_inventory.csv"
DOWNLOAD_INVENTORY = ROOT / "data" / "processed" / "worldcover" / "worldcover_download_inventory.csv"
REPORT_PATH = ROOT / "docs" / "WORLDCOVER_DOWNLOAD_REPORT.md"
MAP_DIR = ROOT / "data" / "raw" / "worldcover" / "esa_worldcover_2021_v200" / "map"
URL_PREFIX = "https://esa-worldcover.s3.amazonaws.com/v200/2021/map/"
APPROVED_TILES = (
    "N21E066",
    "N24E060",
    "N24E063",
    "N24E066",
    "N24E069",
    "N27E060",
    "N27E063",
    "N27E066",
    "N27E069",
    "N27E072",
    "N30E066",
    "N30E069",
    "N30E072",
    "N30E075",
    "N33E069",
    "N33E072",
    "N33E075",
    "N36E069",
    "N36E072",
    "N36E075",
)
SIDE = 36_000
SPACING = 1.0 / 12_000.0
ALLOWED_VALUES = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}
MARGIN_BYTES = 500_000_000
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (5, 15, 30)
CHUNK_BYTES = 256 * 1024
FIELDNAMES = [
    "tile_id",
    "latitude_south",
    "latitude_north",
    "longitude_west",
    "longitude_east",
    "expected_bytes",
    "download_status",
    "local_path",
    "file_size_bytes",
    "sha256",
    "validation_status",
    "width",
    "height",
    "crs",
    "dtype",
    "pixel_size_deg",
    "nodata",
    "last_error",
]


class StopForDisk(RuntimeError):
    """Free space cannot hold the next tile plus a safety margin."""


def file_name(tile_id: str) -> str:
    return f"ESA_WorldCover_10m_2021_v200_{tile_id}_Map.tif"


def object_url(tile_id: str) -> str:
    return f"{URL_PREFIX}{file_name(tile_id)}"


def destination_for(tile_id: str) -> Path:
    return MAP_DIR / file_name(tile_id)


def partial_for(tile_id: str) -> Path:
    return destination_for(tile_id).with_suffix(destination_for(tile_id).suffix + ".partial")


def load_source_rows() -> list[dict[str, str]]:
    with SOURCE_INVENTORY.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["tile_id"] for row in rows]
    if ids != list(APPROVED_TILES):
        raise RuntimeError("The acquisition inventory is not the approved 20-tile list.")
    for row in rows:
        expected = object_url(row["tile_id"])
        if row["source_url"] != expected:
            raise RuntimeError(f"{row['tile_id']} does not use the approved public Map URL.")
        if not row["bytes"].isdigit() or int(row["bytes"]) < 1:
            raise RuntimeError(f"{row['tile_id']} has no expected file size.")
    return rows


def load_download_rows(source_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    stored: dict[str, dict[str, str]] = {}
    if DOWNLOAD_INVENTORY.is_file():
        with DOWNLOAD_INVENTORY.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                stored[row["tile_id"]] = row
    rows = []
    for source in source_rows:
        previous = stored.get(source["tile_id"], {})
        row = {field: previous.get(field, "") for field in FIELDNAMES}
        row["tile_id"] = source["tile_id"]
        row["latitude_south"] = source["latitude_south"]
        row["latitude_north"] = source["latitude_north"]
        row["longitude_west"] = source["longitude_west"]
        row["longitude_east"] = source["longitude_east"]
        row["expected_bytes"] = source["bytes"]
        rows.append(row)
    return rows


def save_download_rows(rows: list[dict[str, str]]) -> None:
    DOWNLOAD_INVENTORY.parent.mkdir(parents=True, exist_ok=True)
    temporary = DOWNLOAD_INVENTORY.with_suffix(".csv.partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(DOWNLOAD_INVENTORY)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_raster(path: Path, row: dict[str, str]) -> dict[str, str]:
    """Read-only check. The file is not reprojected or rewritten."""
    signature = path.read_bytes()[:4]
    if signature[:2] not in {b"II", b"MM"} or signature[2:4] not in {b"\x2a\x00", b"\x00\x2a"}:
        raise ValueError("TIFF signature missing")
    with rasterio.open(path) as dataset:
        if dataset.width != SIDE or dataset.height != SIDE:
            raise ValueError(f"dimensions {dataset.width} by {dataset.height}")
        if dataset.count != 1 or dataset.dtypes[0] != "uint8":
            raise ValueError("expected one uint8 band")
        if dataset.crs is None or dataset.crs.to_epsg() != 4326:
            raise ValueError("CRS is not EPSG:4326")
        if abs(dataset.res[0] - SPACING) > 1e-12 or abs(dataset.res[1] - SPACING) > 1e-12:
            raise ValueError("pixel size is not 1/12000 degree")
        if dataset.nodata is None or float(dataset.nodata) != 0.0:
            raise ValueError("NoData is not 0")
        bounds = dataset.bounds
        expected = (
            (bounds.left, float(row["longitude_west"])),
            (bounds.right, float(row["longitude_east"])),
            (bounds.bottom, float(row["latitude_south"])),
            (bounds.top, float(row["latitude_north"])),
        )
        if any(abs(actual - wanted) > 1e-6 for actual, wanted in expected):
            raise ValueError("tile bounds do not match the 3-degree footprint")
        windows = (
            Window(0, 0, 256, 256),
            Window(SIDE - 256, SIDE - 256, 256, 256),
        )
        for window in windows:
            values = dataset.read(1, window=window)
            if values.shape != (256, 256):
                raise ValueError("raster window could not be read")
            found = set(int(item) for item in values.reshape(-1))
            if not found or not found <= ALLOWED_VALUES:
                raise ValueError("raster window contains a value outside the Map legend")
        return {
            "width": str(dataset.width),
            "height": str(dataset.height),
            "crs": "EPSG:4326",
            "dtype": dataset.dtypes[0],
            "pixel_size_deg": f"{SPACING:.12f}",
            "nodata": "0",
        }


def record_pass(row: dict[str, str], path: Path, status: str) -> None:
    grid = validate_raster(path, row)
    row.update(grid)
    row["download_status"] = status
    row["local_path"] = path.relative_to(ROOT).as_posix()
    row["file_size_bytes"] = str(path.stat().st_size)
    row["sha256"] = sha256_file(path)
    row["validation_status"] = "passed"
    row["last_error"] = ""


def already_valid(row: dict[str, str]) -> bool:
    path = destination_for(row["tile_id"])
    expected = int(row["expected_bytes"])
    if not path.is_file() or path.stat().st_size != expected:
        return False
    if (
        row.get("validation_status") == "passed"
        and row.get("sha256")
        and row.get("file_size_bytes") == str(expected)
    ):
        return True
    try:
        record_pass(row, path, "downloaded")
    except (OSError, ValueError, rasterio.RasterioIOError):
        return False
    return True


def ensure_space(still_needed: int) -> None:
    free = shutil.disk_usage(ROOT).free
    if free < still_needed + MARGIN_BYTES:
        raise StopForDisk(
            f"Free space is {free} bytes and this tile still needs {still_needed} bytes."
        )


def download_bytes(session: requests.Session, row: dict[str, str]) -> None:
    """Resume with curl. HTTP/1.1 range requests completed when the requests client was reset."""
    del session
    expected = int(row['expected_bytes'])
    temporary = partial_for(row['tile_id'])
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    existing = temporary.stat().st_size if temporary.is_file() else 0
    if existing > expected:
        temporary.unlink()
        existing = 0
    if existing == expected:
        return
    ensure_space(expected - existing)
    command = [
        'curl.exe',
        '--http1.1',
        '--fail',
        '--retry', '5',
        '--retry-all-errors',
        '--retry-delay', '5',
        '--connect-timeout', '30',
        '--max-time', '7200',
        '-C', '-',
        '-sS',
        '-o', str(temporary),
        object_url(row['tile_id']),
    ]
    completed = subprocess.run(command, check=False)
    if not temporary.is_file():
        raise RuntimeError(f'HTTP curl exit {completed.returncode}')
    written = temporary.stat().st_size
    if written > expected:
        temporary.unlink()
        raise RuntimeError('response exceeded the expected size')
    if written != expected:
        raise RuntimeError(f'incomplete download {written} of {expected}')


def accept_download(row: dict[str, str]) -> None:
    temporary = partial_for(row["tile_id"])
    destination = destination_for(row["tile_id"])
    record_pass(row, temporary, "downloaded")
    temporary.replace(destination)
    row["local_path"] = destination.relative_to(ROOT).as_posix()


def failure_label(exc: Exception) -> str:
    if isinstance(exc, requests.RequestException):
        return "request failed"
    text = str(exc)
    if text.startswith("HTTP ") or text.startswith("incomplete download ") or text.startswith("dimensions "):
        return text[:240]
    if text in {
        "content length does not match the inventory",
        "response exceeded the expected size",
        "TIFF signature missing",
        "expected one uint8 band",
        "CRS is not EPSG:4326",
        "pixel size is not 1/12000 degree",
        "NoData is not 0",
        "tile bounds do not match the 3-degree footprint",
        "raster window could not be read",
        "raster window contains a value outside the Map legend",
    }:
        return text
    return "download or validation failed"


def download_with_retries(session: requests.Session, row: dict[str, str]) -> None:
    last = "download or validation failed"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            download_bytes(session, row)
            accept_download(row)
            return
        except StopForDisk:
            raise
        except (OSError, RuntimeError, ValueError, requests.RequestException, rasterio.RasterioIOError) as exc:
            last = failure_label(exc)
            partial = partial_for(row["tile_id"])
            if partial.is_file() and partial.stat().st_size == int(row["expected_bytes"]):
                partial.unlink()
            if attempt < MAX_ATTEMPTS:
                delay = BACKOFF_SECONDS[attempt - 1]
                print(f"  attempt {attempt} failed; waiting {delay} seconds", flush=True)
                time.sleep(delay)
    raise RuntimeError(last)


def remaining_bytes(rows: list[dict[str, str]]) -> int:
    total = 0
    for row in rows:
        if already_valid(row):
            continue
        expected = int(row["expected_bytes"])
        partial = partial_for(row["tile_id"])
        have = partial.stat().st_size if partial.is_file() else 0
        total += max(0, expected - have)
    return total


def write_report(rows: list[dict[str, str]]) -> None:
    passed = [row for row in rows if row["validation_status"] == "passed"]
    failed = [row for row in rows if row["validation_status"] == "failed"]
    total = sum(int(row["file_size_bytes"]) for row in passed if row["file_size_bytes"].isdigit())
    free = shutil.disk_usage(ROOT).free
    lines = [
        "# WorldCover download",
        "",
        "This step downloaded the Map layer only for the 20 tiles approved in `docs/WORLDCOVER_ACQUISITION_PLAN.md`. The 60-degree Zenodo archives and the InputQuality layer were not requested. The COGs were not reprojected, clipped, mosaicked, or reclassified.",
        "",
        "The public host is `https://esa-worldcover.s3.amazonaws.com`. No account was used.",
        "",
        "## Validation",
        "",
        "A tile passes only when its byte count matches the acquisition inventory, the SHA-256 is recorded, and Rasterio can read it as a 36,000 by 36,000 uint8 GeoTIFF in EPSG:4326 with a pixel size of 1/12000 degree, NoData 0, and the 3-degree bounds named for that tile. Two 256 by 256 windows, at the northwest and southeast corners, must contain only legend values or NoData. The legend values are 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, and 100. The value 0 is NoData, not a land-cover class.",
        "",
        "## Result",
        "",
        f"Validated tiles: {len(passed)} of {len(rows)}. Failed tiles: {len(failed)}. Bytes in validated files: {total}. Free space after the run: {free} bytes.",
        "",
    ]
    if failed:
        lines.append("Failures:")
        lines.append("")
        for row in failed:
            lines.append(f"- `{row['tile_id']}`: {row['last_error'] or 'download or validation failed'}")
        lines.append("")
    lines.extend(
        [
            "Inventory: `data/processed/worldcover/worldcover_download_inventory.csv`.",
            "",
            "Files: `data/raw/worldcover/esa_worldcover_2021_v200/map/`.",
            "",
            "Resume command, which skips every file that already validates:",
            "",
            "```",
            ".venv\\Scripts\\python.exe src\\solar_site\\worldcover_downloader.py",
            "```",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the approved WorldCover Map tiles.")
    parser.add_argument("--dry-run", action="store_true", help="Show pending tiles without downloading.")
    args = parser.parse_args()
    source_rows = load_source_rows()
    rows = load_download_rows(source_rows)
    pending = [row for row in rows if not already_valid(row)]
    needed = remaining_bytes(rows)
    free = shutil.disk_usage(ROOT).free
    print(f"Approved tiles: {len(rows)}", flush=True)
    print(f"Already validated: {len(rows) - len(pending)}", flush=True)
    print(f"Remaining tiles: {len(pending)}", flush=True)
    print("Remaining tile IDs: " + (", ".join(row["tile_id"] for row in pending) if pending else "(none)"), flush=True)
    print(f"Bytes still to download: {needed}", flush=True)
    print(f"Free space: {free} bytes", flush=True)
    if args.dry_run:
        print("Dry run: no files were downloaded and the download inventory was not written.", flush=True)
        return
    if needed and free < needed + MARGIN_BYTES:
        raise StopForDisk(f"Free space is {free} bytes and the remaining download needs {needed} bytes.")
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "SolarSiteIntelligence-WorldCover/1.0"
    failed = 0
    try:
        for row in rows:
            if already_valid(row):
                if row["download_status"] not in {"downloaded", "skipped"}:
                    row["download_status"] = "downloaded"
                row["local_path"] = destination_for(row["tile_id"]).relative_to(ROOT).as_posix()
                save_download_rows(rows)
                continue
            print(f"Downloading {row['tile_id']}", flush=True)
            try:
                download_with_retries(session, row)
                print(f"Validated {row['tile_id']}: {row['file_size_bytes']} bytes", flush=True)
            except StopForDisk as exc:
                row["download_status"] = "pending"
                row["validation_status"] = "pending"
                row["last_error"] = str(exc)[:240]
                save_download_rows(rows)
                write_report(rows)
                raise
            except RuntimeError as exc:
                row["download_status"] = "failed"
                row["validation_status"] = "failed"
                row["last_error"] = str(exc)[:240]
                row["sha256"] = ""
                failed += 1
                print(f"Failed {row['tile_id']}: {row['last_error']}", flush=True)
            save_download_rows(rows)
    finally:
        session.close()
    write_report(rows)
    passed = sum(1 for row in rows if row["validation_status"] == "passed")
    total = sum(int(row["file_size_bytes"]) for row in rows if row["validation_status"] == "passed" and row["file_size_bytes"].isdigit())
    print(f"Validated tiles: {passed} of {len(rows)}", flush=True)
    print(f"Failed tiles: {failed}", flush=True)
    print(f"Bytes in validated files: {total}", flush=True)
    print(f"Free space: {shutil.disk_usage(ROOT).free} bytes", flush=True)
    if failed or passed != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except StopForDisk as exc:
        print(str(exc), flush=True)
        raise SystemExit(1) from exc
