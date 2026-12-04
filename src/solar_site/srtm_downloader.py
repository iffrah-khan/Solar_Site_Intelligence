"""Download validated SRTMGL3 tiles for Pakistan, one archive at a time.

The Earthdata session comes from ``srtm_earthdata_sample``. This module reads
the audited manifest, skips archives that already validate, and does not
replace ``N24E068``. A bare run downloads at most 10 tiles.

    .venv\\Scripts\\python.exe src\\solar_site\\srtm_downloader.py --limit 10

Run the same command again to resume. A tile is pending only when its archive
is missing or does not validate. ``--limit`` applies after that filter.
Failed tiles stay pending. Credentials are not printed.

    .venv\\Scripts\\python.exe src\\solar_site\\srtm_downloader.py --dry-run --limit 10
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import requests

from solar_site.srtm_earthdata_sample import (
    SessionWithHeaderRedirection,
    follow,
    load_login,
    starts_with_zip,
)

MANIFEST_PATH = ROOT / "data" / "processed" / "srtm_tile_manifest.csv"
SRTM_DIR = ROOT / "data" / "raw" / "srtm"
SAMPLE_ID = "N24E068"
PRODUCT = "SRTMGL3.003"
DATA_ROOT = "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected"
# Uncompressed SRTMGL3 is 1201 x 1201 int16, about 2.9 MB. The sample zip is
# 0.63 MB. Refuse a response far above that so one bad redirect cannot fill the disk.
MAX_BYTES = 15_000_000
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (5, 15, 30)
PAUSE_SECONDS = 1
DEFAULT_LIMIT = 10
MIN_FREE_BYTES = 1_000_000_000

GEOMETRY_FIELDS = [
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
TRACKING_FIELDS = [
    "download_status",
    "local_archive_path",
    "file_size_bytes",
    "sha256",
    "validation_status",
    "last_error",
]
FIELDNAMES = GEOMETRY_FIELDS + TRACKING_FIELDS


def tile_url(tile_id: str) -> str:
    granule = f"{tile_id}.SRTMGL3.hgt"
    return f"{DATA_ROOT}/{PRODUCT}/{granule}/{granule}.zip"


def archive_path(tile_id: str) -> Path:
    return SRTM_DIR / f"{tile_id}.SRTMGL3.hgt.zip"


def relative_archive(tile_id: str) -> str:
    return archive_path(tile_id).relative_to(ROOT).as_posix()


def load_manifest() -> list[dict[str, str]]:
    with MANIFEST_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("The SRTM manifest has no rows.")
    for row in rows:
        for field in TRACKING_FIELDS:
            row.setdefault(field, "")
        if row["download_status"] == "":
            row["download_status"] = "pending"
        if row["validation_status"] == "":
            row["validation_status"] = "pending"
    return rows


def save_manifest(rows: list[dict[str, str]]) -> None:
    temporary = MANIFEST_PATH.with_suffix(".csv.partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(MANIFEST_PATH)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_archive(path: Path, tile_id: str) -> None:
    """Reject anything that is not a readable ZIP containing this tile's HGT."""
    if not starts_with_zip(path):
        raise ValueError("ZIP signature missing")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
        names = archive.namelist()
    expected = tile_id.upper()
    hgt_names = [
        name
        for name in names
        if Path(name).name.upper().endswith(".HGT") and expected in Path(name).name.upper()
    ]
    if not hgt_names:
        raise ValueError("expected HGT member missing")


def mark_passed(row: dict[str, str], path: Path, status: str) -> None:
    row["download_status"] = status
    row["local_archive_path"] = path.relative_to(ROOT).as_posix()
    row["file_size_bytes"] = str(path.stat().st_size)
    row["sha256"] = sha256_file(path)
    row["validation_status"] = "passed"
    row["last_error"] = ""
    row["local_archive_exists"] = "true"


def mark_failed(row: dict[str, str], message: str) -> None:
    row["download_status"] = "failed"
    row["validation_status"] = "failed"
    row["last_error"] = message[:240]
    row["local_archive_exists"] = "false"
    row["local_archive_path"] = ""
    row["file_size_bytes"] = ""
    row["sha256"] = ""


def remove_file(path: Path) -> None:
    if path.exists():
        path.unlink()


def archive_is_valid(row: dict[str, str]) -> bool:
    """True when the stored ZIP validates. A passed flag alone is not enough."""
    path = archive_path(row["tile_id"])
    if not path.is_file():
        return False
    recorded_size = row.get("file_size_bytes") or ""
    if (
        row.get("validation_status") == "passed"
        and row.get("sha256")
        and recorded_size.isdigit()
        and int(recorded_size) == path.stat().st_size
    ):
        return True
    try:
        validate_archive(path, row["tile_id"])
    except (OSError, ValueError, zipfile.BadZipFile):
        return False
    return True


def remember_valid(row: dict[str, str]) -> None:
    """Record a valid archive without opening it for writing."""
    path = archive_path(row["tile_id"])
    if row["tile_id"] == SAMPLE_ID:
        status = "skipped"
    elif row.get("download_status") in {"downloaded", "skipped"}:
        status = row["download_status"]
    else:
        status = "downloaded"
    recorded_size = row.get("file_size_bytes") or ""
    if (
        row.get("validation_status") == "passed"
        and row.get("sha256")
        and recorded_size.isdigit()
        and int(recorded_size) == path.stat().st_size
    ):
        row["download_status"] = status
        row["local_archive_path"] = path.relative_to(ROOT).as_posix()
        row["local_archive_exists"] = "true"
        row["last_error"] = ""
        return
    mark_passed(row, path, status)


def pending_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Manifest order, excluding archives that already validate."""
    return [row for row in rows if not archive_is_valid(row)]


def download_once(session: SessionWithHeaderRedirection, tile_id: str) -> Path:
    destination = archive_path(tile_id)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    remove_file(temporary)
    response = None
    handle = None
    try:
        response, chain = follow(session, tile_url(tile_id))
        for line in chain:
            print(f"  {line}")
        if response.status_code != 200:
            code = response.status_code
            response.close()
            response = None
            raise RuntimeError(f"HTTP {code}")
        content_type = response.headers.get("Content-Type", "")
        if "text/html" in content_type.lower() or "json" in content_type.lower():
            raise RuntimeError("response was not an elevation archive")
        declared = response.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > MAX_BYTES:
            raise RuntimeError("response exceeded the one-tile size cap")
        handle = temporary.open("wb")
        written = 0
        for chunk in response.iter_content(65536):
            if not chunk:
                continue
            written += len(chunk)
            if written > MAX_BYTES:
                raise RuntimeError("response exceeded the one-tile size cap")
            handle.write(chunk)
        handle.close()
        handle = None
        response.close()
        response = None
        validate_archive(temporary, tile_id)
        if destination.exists():
            try:
                validate_archive(destination, tile_id)
            except (OSError, ValueError, zipfile.BadZipFile):
                destination.unlink()
            else:
                remove_file(temporary)
                return destination
        temporary.replace(destination)
        return destination
    finally:
        if handle is not None and not handle.closed:
            handle.close()
        if response is not None:
            response.close()
        remove_file(temporary)


def safe_failure_message(exc: Exception) -> str:
    """A status label with no URL, header, cookie, or credential."""
    if isinstance(exc, requests.RequestException):
        return "request failed"
    if isinstance(exc, (zipfile.BadZipFile, ValueError)):
        return "ZIP validation failed"
    if isinstance(exc, OSError):
        return "could not write the archive"
    text = str(exc)
    if text.startswith("HTTP ") and text[5:].isdigit():
        return text
    if text in {
        "response was not an elevation archive",
        "response exceeded the one-tile size cap",
    }:
        return text
    return "download or validation failed"


def download_with_retries(session: SessionWithHeaderRedirection, tile_id: str) -> None:
    last_message = "download or validation failed"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            download_once(session, tile_id)
            return
        except (OSError, RuntimeError, requests.RequestException, zipfile.BadZipFile, ValueError) as exc:
            last_message = safe_failure_message(exc)
            if attempt < MAX_ATTEMPTS:
                delay = BACKOFF_SECONDS[attempt - 1]
                print(f"  attempt {attempt} failed; waiting {delay} seconds")
                time.sleep(delay)
    raise RuntimeError(last_message)


def select_batch(rows: list[dict[str, str]], limit: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    ids = [row["tile_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("The manifest contains duplicate tile IDs.")
    if SAMPLE_ID not in ids:
        raise RuntimeError("The validated sample is missing from the manifest.")
    sample = archive_path(SAMPLE_ID)
    if not sample.is_file():
        raise RuntimeError("The validated sample archive is missing. Download stopped.")
    try:
        validate_archive(sample, SAMPLE_ID)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise RuntimeError("The existing sample failed validation. It was not replaced.") from exc
    positive = [row for row in rows if row["intersection_class"] == "positive_area_intersection"]
    if len(positive) != len(rows):
        raise RuntimeError("The manifest contains a row that is not a positive-area tile.")
    pending = pending_rows(rows)
    batch = pending[:limit]
    validated = len(rows) - len(pending)
    free = shutil.disk_usage(ROOT).free
    estimated = sample.stat().st_size * max(len(pending), 1)
    print(f"Manifest rows: {len(rows)}")
    print(f"Validated archives, including the sample: {validated}")
    print(f"Remaining tiles: {len(pending)}")
    print(f"This batch: {len(batch)}")
    print("Batch tile IDs: " + (", ".join(row["tile_id"] for row in batch) if batch else "(none)"))
    print(f"Free space on the project drive: {free / 1_000_000_000:.2f} GB")
    print(f"Storage estimate for the remaining tiles, using the sample size: {estimated / 1_000_000:.1f} MB")
    print(f"Per-tile refusal cap: {MAX_BYTES} bytes")
    return pending, batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a limited batch of Pakistan SRTMGL3 tiles.")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Maximum new tiles to download. Default: 10.")
    parser.add_argument("--dry-run", action="store_true", help="Show the pending batch without downloading or writing.")
    args = parser.parse_args()
    if args.limit < 1:
        raise SystemExit("The batch limit must be at least 1.")
    rows = load_manifest()
    pending, batch = select_batch(rows, args.limit)
    if args.dry_run:
        print("Dry run: no archives were downloaded and the manifest was not written.")
        return
    free = shutil.disk_usage(ROOT).free
    estimated = archive_path(SAMPLE_ID).stat().st_size * max(len(pending), 1)
    if free < MIN_FREE_BYTES:
        raise RuntimeError("Free space is below 1 GB. No download was started.")
    if free < estimated:
        raise RuntimeError("Free space is below the sample-size estimate. No download was started.")
    for row in rows:
        if archive_is_valid(row):
            remember_valid(row)
        elif row["download_status"] != "failed":
            row["download_status"] = "pending"
            row["validation_status"] = "pending"
            row["local_archive_exists"] = "false"
    save_manifest(rows)
    if not batch:
        print("No tiles remain for this batch.")
        print(f"Validated archives, including the sample: {len(rows) - len(pending_rows(rows))}")
        print(f"Remaining tiles: {len(pending_rows(rows))}")
        return
    _path, username, password = load_login()
    print(f"Using Earthdata login from {_path.name} in the user home directory.")
    print("The password is not printed.")
    session = SessionWithHeaderRedirection(username, password)
    session.headers["User-Agent"] = "SolarSiteIntelligence-SRTM-batch/1.0"
    downloaded = 0
    failed = 0
    skipped = sum(1 for row in rows if row["download_status"] == "skipped")
    new_bytes = 0
    for index, row in enumerate(batch):
        tile_id = row["tile_id"]
        if archive_is_valid(row):
            remember_valid(row)
            skipped += 1
            print(f"Skipped {tile_id}: archive already validates.")
            save_manifest(rows)
            continue
        print(f"Downloading {tile_id}")
        try:
            download_with_retries(session, tile_id)
            path = archive_path(tile_id)
            mark_passed(row, path, "downloaded")
            downloaded += 1
            new_bytes += path.stat().st_size
            print(f"Validated {tile_id}: {row['file_size_bytes']} bytes")
        except RuntimeError as exc:
            mark_failed(row, str(exc))
            failed += 1
            print(f"Failed {tile_id}: {row['last_error']}")
        save_manifest(rows)
        if index + 1 < len(batch):
            time.sleep(PAUSE_SECONDS)
    session.close()
    still_pending = pending_rows(rows)
    print(f"Successful downloads: {downloaded}")
    print(f"Failed downloads: {failed}")
    print(f"Skipped tiles: {skipped}")
    print(f"Bytes downloaded this batch: {new_bytes}")
    print(f"Validated archives, including the sample: {len(rows) - len(still_pending)}")
    print(f"Remaining tiles: {len(still_pending)}")


if __name__ == "__main__":
    main()
