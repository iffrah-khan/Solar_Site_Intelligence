"""Small Phase 1 access checks. Does not download national datasets.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe src\\solar_site\\phase1_access_checks.py
"""

from __future__ import annotations

import json
import struct
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
TIMEOUT = 60
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SolarSiteIntelligence-Phase1/1.0 (educational access test)"})


def save_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def response_note(response: requests.Response, body_limit: int = 1500) -> dict:
    text = ""
    try:
        text = response.text[:body_limit]
    except Exception as exc:  # pragma: no cover - defensive
        text = f"<body could not be decoded: {exc}>"
    return {
        "url": response.url,
        "status_code": response.status_code,
        "content_type": response.headers.get("Content-Type"),
        "content_length_header": response.headers.get("Content-Length"),
        "body_excerpt": text,
    }


def nasa_power() -> dict:
    """One small regional climatology request at the API's native grid."""
    url = "https://power.larc.nasa.gov/api/temporal/climatology/regional"
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN",
        "community": "RE",
        "latitude-min": "24",
        "latitude-max": "25",
        "longitude-min": "67",
        "longitude-max": "68",
        "format": "JSON",
    }
    out = RAW / "nasa_power" / "power_climatology_regional_sample.json"
    result = {"source": "NASA POWER", "request_params": params, "sample_file": str(out.relative_to(ROOT)).replace("\\", "/")}
    try:
        response = SESSION.get(url, params=params, timeout=TIMEOUT)
        result["http_status"] = response.status_code
        result["final_url"] = response.url
        if response.status_code != 200:
            save_text(RAW / "nasa_power" / "power_error.txt", response.text[:8000])
            result["success"] = False
            result["error_excerpt"] = response.text[:1500]
            return result
        payload = response.json()
        save_text(out, json.dumps(payload, indent=2))
        features = payload.get("features") or []
        coords = []
        for feature in features:
            geometry = feature.get("geometry") or {}
            coords.append(geometry.get("coordinates"))
        header = payload.get("header") or {}
        parameter_meta = (payload.get("parameters") or {}).get("ALLSKY_SFC_SW_DWN") or {}
        # Point responses use properties.parameter; regional responses use features.
        result.update(
            {
                "success": True,
                "header": header,
                "parameter_metadata": parameter_meta,
                "feature_count": len(features),
                "coordinates": coords,
                "top_level_keys": sorted(payload.keys()),
            }
        )
        if features:
            props = (features[0].get("properties") or {}).get("parameter") or {}
            result["first_feature_parameters"] = props
        return result
    except Exception as exc:
        result["success"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


def srtm() -> dict:
    """Try the USGS SRTMGL3 3-arc-second tile that covers 24N, 67E. Do not switch products."""
    url = "https://e4ftl01.cr.usgs.gov/MEASURES/SRTMGL3.003/2000.02.11/N24E067.SRTMGL3.hgt.zip"
    result = {
        "source": "USGS SRTMGL3",
        "product": "SRTMGL3.003",
        "url": url,
        "note": "One 1-degree tile name only. The file is not saved unless the server returns a small successful body.",
    }
    try:
        response = SESSION.get(url, timeout=TIMEOUT, stream=True, allow_redirects=True)
        result["http_status"] = response.status_code
        result["final_url"] = response.url
        result["headers"] = {
            key: response.headers.get(key)
            for key in ("Content-Type", "Content-Length", "WWW-Authenticate", "Location")
        }
        # Read at most 4 KB so a login page or error is recorded and a raster is not pulled in.
        chunk = next(response.iter_content(4096), b"")
        response.close()
        excerpt_path = RAW / "srtm" / "srtmgl3_access_attempt.txt"
        header_lines = [f"status: {response.status_code}", f"final_url: {response.url}"]
        for key, value in result["headers"].items():
            header_lines.append(f"{key}: {value}")
        header_lines.append("")
        try:
            header_lines.append(chunk.decode("utf-8", errors="replace")[:2000])
        except Exception:
            header_lines.append(repr(chunk[:200]))
        save_text(excerpt_path, "\n".join(header_lines))
        result["sample_file"] = str(excerpt_path.relative_to(ROOT)).replace("\\", "/")
        result["bytes_read"] = len(chunk)
        result["success"] = response.status_code == 200 and len(chunk) > 0 and not chunk.startswith(b"<")
        if response.status_code in (401, 403):
            result["success"] = False
            result["blocked_reason"] = "USGS returned an authentication or forbidden response. No alternative DEM was requested."
        elif response.status_code != 200:
            result["success"] = False
        return result
    except Exception as exc:
        result["success"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


def _parse_tiff_prefix(data: bytes) -> dict:
    """Read endianness, dimensions, and a ModelPixelScale tag if they sit in the first bytes."""
    info = {"prefix_bytes": len(data)}
    if len(data) < 16 or data[:2] not in (b"II", b"MM"):
        info["tiff"] = False
        return info
    info["tiff"] = True
    little = data[:2] == b"II"
    endian = "<" if little else ">"
    info["endian"] = "little" if little else "big"
    magic, ifd_offset = struct.unpack_from(endian + "HI", data, 2)
    info["magic"] = magic
    info["ifd_offset"] = ifd_offset
    if ifd_offset + 2 > len(data):
        info["ifd_in_prefix"] = False
        return info
    (count,) = struct.unpack_from(endian + "H", data, ifd_offset)
    info["ifd_entry_count"] = count
    pos = ifd_offset + 2
    tags = {}
    for _ in range(count):
        if pos + 12 > len(data):
            break
        tag, typ, nvals, raw = struct.unpack_from(endian + "HHII", data, pos)
        tags[tag] = {"type": typ, "count": nvals, "value_or_offset": raw}
        pos += 12
    # 256 ImageWidth, 257 ImageLength, 33550 ModelPixelScale is a GeoKey double offset, often not inline.
    if 256 in tags:
        info["image_width"] = tags[256]["value_or_offset"]
    if 257 in tags:
        info["image_length"] = tags[257]["value_or_offset"]
    info["tag_ids"] = sorted(tags)
    return info


def worldcover() -> dict:
    tile_url = (
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
        "v200/2021/map/ESA_WorldCover_10m_2021_v200_N24E066_Map.tif"
    )
    legend_url = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_Map.sld"
    result = {"source": "ESA WorldCover 2021 v200", "tile_url": tile_url, "legend_url": legend_url}
    try:
        head = SESSION.head(tile_url, timeout=TIMEOUT, allow_redirects=True)
        result["head_status"] = head.status_code
        result["head_headers"] = {
            key: head.headers.get(key)
            for key in ("Content-Type", "Content-Length", "Accept-Ranges")
        }
        result["head_final_url"] = head.url
        got = SESSION.get(
            tile_url,
            headers={"Range": "bytes=0-65535"},
            timeout=TIMEOUT,
            stream=True,
        )
        prefix = b""
        for chunk in got.iter_content(16384):
            prefix += chunk
            if len(prefix) >= 65536:
                break
        got.close()
        prefix = prefix[:65536]
        prefix_path = RAW / "worldcover" / "worldcover_n24e066_header.bin"
        save_bytes(prefix_path, prefix)
        result["range_status"] = got.status_code
        result["range_content_range"] = got.headers.get("Content-Range")
        result["prefix_file"] = str(prefix_path.relative_to(ROOT)).replace("\\", "/")
        result["tiff"] = _parse_tiff_prefix(prefix)
        legend = SESSION.get(legend_url, timeout=TIMEOUT)
        result["legend_status"] = legend.status_code
        if legend.status_code == 200:
            legend_path = RAW / "worldcover" / "worldcover_2021_v200_map.sld"
            # Keep the legend only if it is small. A style file should be kilobytes, not a raster.
            if len(legend.content) <= 200_000:
                save_bytes(legend_path, legend.content)
                result["legend_file"] = str(legend_path.relative_to(ROOT)).replace("\\", "/")
            result["legend_bytes"] = len(legend.content)
            result["legend_excerpt"] = legend.text[:2500]
        else:
            result["legend_excerpt"] = legend.text[:1000]
        tile_ok = head.status_code == 200 and got.status_code in (200, 206) and result["tiff"].get("tiff")
        result["success"] = bool(tile_ok)
        result["full_tile_not_downloaded"] = True
        return result
    except Exception as exc:
        result["success"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


def osm() -> dict:
    page_url = "https://download.geofabrik.de/asia/pakistan.html"
    result = {"source": "Geofabrik Pakistan extract", "url": page_url}
    try:
        response = SESSION.get(page_url, timeout=TIMEOUT)
        result["http_status"] = response.status_code
        page_path = RAW / "osm" / "geofabrik_pakistan.html"
        if response.status_code == 200:
            save_text(page_path, response.text)
            result["sample_file"] = str(page_path.relative_to(ROOT)).replace("\\", "/")
            result["success"] = True
            text = response.text
            result["page_length"] = len(text)
            # Keep the lines that name files, dates, or the licence so the report can quote the page.
            interesting = []
            for line in text.splitlines():
                low = line.lower()
                if any(token in low for token in ("pbf", "shp", "osm", "license", "odbl", "updated", "mb", "gb", "road")):
                    cleaned = " ".join(line.split())
                    if cleaned and cleaned not in interesting:
                        interesting.append(cleaned)
            result["interesting_lines"] = interesting[:80]
        else:
            result["success"] = False
            result["error_excerpt"] = response.text[:1500]
        return result
    except Exception as exc:
        result["success"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {
        "checked_at_utc": stamp,
        "nasa_power": nasa_power(),
        "srtm": srtm(),
        "worldcover": worldcover(),
        "osm": osm(),
    }
    out = RAW / "phase1_access_summary.json"
    save_text(out, json.dumps(summary, indent=2))
    print(json.dumps({"summary_file": str(out), "success": {k: summary[k].get("success") for k in ("nasa_power", "srtm", "worldcover", "osm")}}, indent=2))


if __name__ == "__main__":
    main()
