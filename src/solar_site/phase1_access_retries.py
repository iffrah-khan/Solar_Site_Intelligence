"""Follow-up Phase 1 requests after the first recorded failures.

The first attempt is kept in data/raw/phase1_access_summary.json.
This script does not replace SRTM with another elevation product.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
TIMEOUT = 90
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SolarSiteIntelligence-Phase1/1.0 (educational access test)"})


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def nasa_power() -> dict:
    url = "https://power.larc.nasa.gov/api/temporal/climatology/regional"
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN",
        "community": "RE",
        "latitude-min": "24",
        "latitude-max": "26",
        "longitude-min": "67",
        "longitude-max": "69",
        "format": "JSON",
    }
    result = {
        "why_retry": "The 1-degree box returned HTTP 422 asking for at least a 2 degree range.",
        "request_params": params,
    }
    response = SESSION.get(url, params=params, timeout=TIMEOUT)
    result["http_status"] = response.status_code
    result["final_url"] = response.url
    if response.status_code != 200:
        save_text(RAW / "nasa_power" / "power_retry_error.txt", response.text[:8000])
        result["success"] = False
        result["error_excerpt"] = response.text[:2000]
        return result
    payload = response.json()
    out = RAW / "nasa_power" / "power_climatology_regional_sample.json"
    save_text(out, json.dumps(payload, indent=2))
    features = payload.get("features") or []
    coords = []
    for feature in features:
        coords.append((feature.get("geometry") or {}).get("coordinates"))
    result.update(
        {
            "success": True,
            "sample_file": str(out.relative_to(ROOT)).replace("\\", "/"),
            "header": payload.get("header"),
            "parameter_metadata": (payload.get("parameters") or {}).get("ALLSKY_SFC_SW_DWN"),
            "feature_count": len(features),
            "coordinates": coords,
            "top_level_keys": sorted(payload.keys()),
        }
    )
    if features:
        result["first_feature_parameter"] = ((features[0].get("properties") or {}).get("parameter") or {})
    return result


def srtm() -> dict:
    """Locate the official SRTMGL3 granule. Read only a directory listing or an error page."""
    checks = []
    urls = [
        "https://e4ftl01.cr.usgs.gov/MEASURES/SRTMGL3.003/",
        "https://e4ftl01.cr.usgs.gov/MEASURES/SRTMGL3.003/2000.02.11/",
        "https://cmr.earthdata.nasa.gov/search/granules.json?short_name=SRTMGL3&bounding_box=67,24,68,25&page_size=2",
    ]
    for url in urls:
        item = {"url": url}
        try:
            response = SESSION.get(url, timeout=TIMEOUT, stream=True)
            item["http_status"] = response.status_code
            item["content_type"] = response.headers.get("Content-Type")
            item["www_authenticate"] = response.headers.get("WWW-Authenticate")
            body = next(response.iter_content(20000), b"")
            response.close()
            text = body.decode("utf-8", errors="replace")
            item["excerpt"] = text[:2500]
            item["bytes_read"] = len(body)
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
        checks.append(item)
    save_text(RAW / "srtm" / "srtm_followup.txt", json.dumps(checks, indent=2))
    return {"success": False, "checks": checks, "sample_file": "data/raw/srtm/srtm_followup.txt"}


def worldcover() -> dict:
    urls = [
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N24E066_Map.tif",
        "https://esa-worldcover.s3.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N24E066_Map.tif",
    ]
    checks = []
    for url in urls:
        item = {"url": url}
        try:
            response = SESSION.get(url, headers={"Range": "bytes=0-4095"}, timeout=TIMEOUT, stream=True)
            item["http_status"] = response.status_code
            item["content_range"] = response.headers.get("Content-Range")
            item["content_type"] = response.headers.get("Content-Type")
            item["content_length"] = response.headers.get("Content-Length")
            prefix = next(response.iter_content(4096), b"")
            response.close()
            item["prefix_ascii"] = prefix[:16].decode("latin1", errors="replace")
            item["prefix_is_tiff"] = prefix[:2] in (b"II", b"MM")
            item["bytes_read"] = len(prefix)
            if item["prefix_is_tiff"]:
                save_bytes(RAW / "worldcover" / "worldcover_n24e066_header.bin", prefix)
                item["sample_file"] = "data/raw/worldcover/worldcover_n24e066_header.bin"
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
        checks.append(item)
        if item.get("prefix_is_tiff"):
            break
    legend_urls = [
        "https://raw.githubusercontent.com/ESA-WorldCover/esa-worldcover-datasets/main/data/ESA_WorldCover_10m_2021_v200_Legend.txt",
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_Map.sld",
    ]
    legends = []
    for url in legend_urls:
        item = {"url": url}
        try:
            response = SESSION.get(url, timeout=TIMEOUT)
            item["http_status"] = response.status_code
            item["bytes"] = len(response.content)
            item["excerpt"] = response.text[:2000]
            if response.status_code == 200 and len(response.content) <= 200_000:
                name = "worldcover_legend.txt" if url.endswith(".txt") else "worldcover_2021_v200_map.sld"
                save_bytes(RAW / "worldcover" / name, response.content)
                item["sample_file"] = f"data/raw/worldcover/{name}"
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
        legends.append(item)
    tiff_ok = any(item.get("prefix_is_tiff") for item in checks)
    return {"success": tiff_ok, "tile_checks": checks, "legend_checks": legends}


def osm_details() -> dict:
    result = {}
    poly_url = "https://download.geofabrik.de/asia/pakistan.poly"
    try:
        response = SESSION.get(poly_url, timeout=TIMEOUT)
        result["poly_status"] = response.status_code
        result["poly_bytes"] = len(response.content)
        if response.status_code == 200 and len(response.content) < 100_000:
            save_text(RAW / "osm" / "pakistan.poly", response.text)
            result["poly_file"] = "data/raw/osm/pakistan.poly"
            result["poly_excerpt"] = response.text[:500]
    except Exception as exc:
        result["poly_error"] = f"{type(exc).__name__}: {exc}"
    tag_url = "https://taginfo.geofabrik.de/asia:pakistan/api/4/key/values?key=highway&page=1&rp=40&sortname=count&sortorder=desc"
    try:
        response = SESSION.get(tag_url, timeout=TIMEOUT)
        result["taginfo_status"] = response.status_code
        if response.status_code == 200:
            payload = response.json()
            save_text(RAW / "osm" / "highway_values.json", json.dumps(payload, indent=2))
            result["taginfo_file"] = "data/raw/osm/highway_values.json"
            result["highway_values"] = [
                {"value": row.get("value"), "count": row.get("count")}
                for row in (payload.get("data") or [])
            ]
        else:
            result["taginfo_excerpt"] = response.text[:1000]
    except Exception as exc:
        result["taginfo_error"] = f"{type(exc).__name__}: {exc}"
    pdf_url = "https://download.geofabrik.de/osm-data-in-gis-formats-free.pdf"
    try:
        response = SESSION.get(pdf_url, timeout=TIMEOUT, stream=True)
        result["format_pdf_status"] = response.status_code
        result["format_pdf_type"] = response.headers.get("Content-Type")
        result["format_pdf_length"] = response.headers.get("Content-Length")
        # Do not store the PDF. Record only that the format note is reachable.
        response.close()
    except Exception as exc:
        result["format_pdf_error"] = f"{type(exc).__name__}: {exc}"
    result["success"] = result.get("poly_status") == 200
    return result


def main() -> None:
    summary = {
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nasa_power": nasa_power(),
        "srtm": srtm(),
        "worldcover": worldcover(),
        "osm": osm_details(),
    }
    save_text(RAW / "phase1_access_retries.json", json.dumps(summary, indent=2))
    print(json.dumps({
        "nasa_power": summary["nasa_power"].get("success"),
        "nasa_status": summary["nasa_power"].get("http_status"),
        "worldcover": summary["worldcover"].get("success"),
        "osm_poly": summary["osm"].get("poly_status"),
        "osm_highways": summary["osm"].get("taginfo_status"),
        "srtm_statuses": [c.get("http_status") for c in summary["srtm"]["checks"]],
    }, indent=2))


if __name__ == "__main__":
    main()
