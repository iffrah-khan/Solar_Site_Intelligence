"""Download one small SRTMGL3 tile after Earthdata credentials exist.

Credentials are read from an explicit ``machine urs.earthdata.nasa.gov`` entry
in the Windows user home file ``_netrc`` or ``.netrc``. A ``default`` entry is
not accepted. Nothing in this file is a username or a password.

HTTP Basic credentials are attached only to ``urs.earthdata.nasa.gov`` and to
the LP DAAC host for this tile. They are removed for every other host.
The same ``requests.Session`` keeps the Earthdata cookies across 301, 302,
303, 307, and 308 redirects. ``trust_env`` is off so ``requests`` does not
attach the netrc file itself.

Do not run this until ``%USERPROFILE%\\_netrc`` exists. It saves one zip,
``data/raw/srtm/N24E068.SRTMGL3.hgt.zip``, and only after the body starts with
a ZIP header. It does not download a national mosaic.

    .venv\\Scripts\\python.exe src\\solar_site\\srtm_earthdata_sample.py
"""

from __future__ import annotations

import os
import sys
import zipfile
from netrc import NetrcParseError, netrc
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlparse

import requests
from requests.auth import HTTPBasicAuth

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
URS = "urs.earthdata.nasa.gov"
TILE_URL = (
    "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/"
    "SRTMGL3.003/N24E068.SRTMGL3.hgt/N24E068.SRTMGL3.hgt.zip"
)
OUT = ROOT / "data" / "raw" / "srtm" / "N24E068.SRTMGL3.hgt.zip"
# The CMR record for this granule was about 0.60 MB. Refuse anything larger.
MAX_BYTES = 5_000_000
ZIP_MAGIC = b"PK\x03\x04"
DATA_HOST = "data.lpdaac.earthdatacloud.nasa.gov"
# Basic credentials may be sent only to Earthdata Login and this LP DAAC host.
# No other host receives them.
ALLOWED_AUTH_HOSTS = {URS, DATA_HOST}


def public_url(url: str) -> str:
    """Scheme, host, and path only. Query strings can carry login codes."""
    parsed = urlparse(url)
    host = parsed.hostname or ""
    return f"{parsed.scheme}://{host}{parsed.path}"


class SessionWithHeaderRedirection(requests.Session):
    """Send Earthdata Basic auth only to allowlisted hosts."""

    def __init__(self, username: str, password: str) -> None:
        super().__init__()
        self._username = username
        self._password = password
        self.trust_env = False

    def prepare_request(self, request):  # type: ignore[override]
        prepared = super().prepare_request(request)
        self._apply_auth(prepared)
        return prepared

    def rebuild_auth(self, prepared_request, response):  # type: ignore[override]
        # Do not call Session.rebuild_auth. It can reattach netrc credentials
        # for whatever host the redirect happens to name.
        self._apply_auth(prepared_request)

    def _apply_auth(self, prepared_request) -> None:
        prepared_request.headers.pop("Authorization", None)
        host = (urlparse(prepared_request.url).hostname or "").lower()
        # LP DAAC's current host expects the same preemptive Basic header NASA
        # documents for Earthdata redirects. The header is still host-limited.
        if host in ALLOWED_AUTH_HOSTS and (host == URS or host == DATA_HOST):
            HTTPBasicAuth(self._username, self._password)(prepared_request)


def netrc_candidates() -> list[Path]:
    names = ("_netrc", ".netrc") if os.name == "nt" else (".netrc", "_netrc")
    return [HOME / name for name in names]


def inside_project(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
        return True
    except ValueError:
        return False


def load_login() -> tuple[Path, str, str]:
    found = [path for path in netrc_candidates() if path.is_file()]
    if not found:
        expected = netrc_candidates()[0]
        print("No Earthdata netrc file was found in the user home directory.")
        print(f"Create {expected} locally, then run this script again.")
        print("Do not put that file in the Solar_Site_Intelligence folder.")
        print("Do not paste the password into the agent chat.")
        sys.exit(2)
    path = found[0]
    if inside_project(path):
        print(f"Refusing to read credentials from the project tree: {path}")
        sys.exit(2)
    try:
        parsed = netrc(str(path))
    except NetrcParseError:
        print(f"{path.name} could not be parsed. Check the three-line format and save it as ANSI, without a BOM.")
        sys.exit(2)
    hosts = {name.lower(): name for name in parsed.hosts}
    if URS not in hosts:
        print(f"{path.name} has no machine entry for {URS}. A default entry is not used.")
        sys.exit(2)
    login, _account, password = parsed.hosts[hosts[URS]]
    if not login or not password or not login.strip() or not password.strip():
        print(f"{path.name} has no login and password for {URS}.")
        sys.exit(2)
    return path, login, password


def starts_with_zip(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(4) == ZIP_MAGIC
    except OSError:
        return False


def validate_zip(path: Path) -> list[str]:
    """Return HGT names inside a readable ZIP. Raise if the archive is not intact."""
    if not starts_with_zip(path):
        raise ValueError("file does not start with a ZIP signature")
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"ZIP integrity check failed on {bad}")
        names = archive.namelist()
    hgt_names = [name for name in names if name.lower().endswith(".hgt")]
    if not hgt_names:
        raise ValueError("ZIP contains no .hgt file")
    if not any("N24E068" in name.upper() for name in hgt_names):
        raise ValueError("ZIP does not contain the N24E068 HGT")
    return hgt_names


def hop_line(response: requests.Response) -> str:
    parsed = urlparse(response.url)
    host = (parsed.hostname or "").lower()
    auth = "auth-sent" if host in ALLOWED_AUTH_HOSTS and response.request.headers.get("Authorization") else "no-auth-header"
    client_ids = parse_qs(parsed.query).get("client_id", [])
    client = f" client_id={client_ids[0]}" if client_ids else ""
    return f"HTTP {response.status_code} {public_url(response.url)} {auth}{client}"


def follow(session: SessionWithHeaderRedirection, url: str) -> tuple[requests.Response, list[str]]:
    """Walk the Earthdata redirect chain on one cookie-keeping session.

    The granule URL is requested again after login. The first response is only
    a redirect, and the later response is the file. Deduplicating by path
    stopped that second request at the HTTP 301 from ``/login``. A redirect is
    skipped only when it points at the same URL just requested. Query strings
    are not printed. Basic credentials stay on the allowlisted hosts.
    """
    chain: list[str] = []
    current = url
    response: requests.Response | None = None
    for _ in range(8):
        response = session.get(current, allow_redirects=False, stream=True, timeout=120)
        chain.append(hop_line(response))
        location = response.headers.get("Location")
        if response.status_code in (301, 302, 303, 307, 308) and location:
            nxt = urljoin(response.url, location)
            response.close()
            if nxt == current:
                break
            current = nxt
            continue
        return response, chain
    if response is None:
        raise requests.RequestException("No response was received.")
    return response, chain


def close_quietly(handle) -> None:
    if handle is not None and not handle.closed:
        handle.close()


def remove_partial(path: Path) -> None:
    if path.exists():
        path.unlink()


def download(username: str, password: str) -> None:
    session = SessionWithHeaderRedirection(username, password)
    session.headers["User-Agent"] = "SolarSiteIntelligence-SRTM-sample/1.0"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT.with_suffix(OUT.suffix + ".partial")
    handle = None
    saved = False
    response = None
    try:
        remove_partial(temporary)
        response, chain = follow(session, TILE_URL)
        print("Redirect chain:")
        for line in chain:
            print(line)
        if response.status_code != 200:
            print(f"Download failed with HTTP {response.status_code}.")
            challenge = response.headers.get("WWW-Authenticate", "")
            if challenge:
                print(f"WWW-Authenticate: {challenge[:300]}")
            body = response.content[:400].decode("utf-8", errors="replace")
            body = body.replace(username, "[login]")
            if password:
                body = body.replace(password, "[password]")
            print("Body excerpt: " + " ".join(body.split()))
            print("No elevation file was saved.")
            sys.exit(1)
        content_type = response.headers.get("Content-Type", "")
        if "text/html" in content_type.lower() or "json" in content_type.lower():
            print(f"Refusing a {content_type} body. No elevation file was saved.")
            sys.exit(1)
        declared = response.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > MAX_BYTES:
            print(f"Refusing the response. Content-Length {declared} exceeds the one-tile cap.")
            sys.exit(1)
        handle = temporary.open("wb")
        written = 0
        for chunk in response.iter_content(65536):
            if not chunk:
                continue
            written += len(chunk)
            if written > MAX_BYTES:
                print("Refusing the response. It grew past the one-tile cap.")
                sys.exit(1)
            handle.write(chunk)
        close_quietly(handle)
        handle = None
        response.close()
        response = None
        try:
            hgt_names = validate_zip(temporary)
        except (ValueError, zipfile.BadZipFile) as exc:
            print(f"The response failed ZIP validation: {exc}")
            print("No elevation file was saved.")
            sys.exit(1)
        temporary.replace(OUT)
        saved = True
        print(f"Saved {OUT.relative_to(ROOT).as_posix()} ({written} bytes).")
        print("HGT members: " + ", ".join(hgt_names))
        print("ZIP signature, integrity check, and N24E068 HGT presence passed.")
        print("One SRTMGL3 tile only. National collection has not started.")
    except requests.RequestException:
        print("The download failed before a valid ZIP was saved.")
        sys.exit(1)
    finally:
        close_quietly(handle)
        if response is not None:
            response.close()
        if not saved:
            remove_partial(temporary)


def main() -> None:
    path, username, password = load_login()
    print(f"Using Earthdata login from {path.name} in the user home directory.")
    print("The password is not printed.")
    download(username, password)


if __name__ == "__main__":
    main()
