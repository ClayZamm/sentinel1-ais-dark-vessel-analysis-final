"""Copernicus Data Space authentication and Sentinel-1 download."""

from __future__ import annotations

import os
import time
from pathlib import Path
from urllib.parse import quote

import requests
from dotenv import load_dotenv

CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products"
TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def _backoff(attempt: int, *, base_seconds: int = 5, cap_seconds: int = 120) -> None:
    time.sleep(min(base_seconds * 2 ** (attempt - 1), cap_seconds))


def _credentials(
    username: str | None = None, password: str | None = None
) -> tuple[str, str]:
    load_dotenv()
    username = username or os.getenv("CDSE_USERNAME")
    password = password or os.getenv("CDSE_PASSWORD")
    if not username or not password:
        raise ValueError(
            "Missing CDSE credentials. Set CDSE_USERNAME and CDSE_PASSWORD "
            "in your environment or .env file."
        )
    return username, password


def get_access_token(
    session: requests.Session,
    *,
    username: str | None = None,
    password: str | None = None,
    retries: int = 3,
    timeout: tuple[int, int] = (60, 300),
) -> str:
    """Obtain a Copernicus Data Space access token."""
    username, password = _credentials(username, password)
    payload = {
        "client_id": "cdse-public",
        "grant_type": "password",
        "username": username,
        "password": password,
    }
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = session.post(TOKEN_URL, data=payload, timeout=timeout)
            response.raise_for_status()
            return response.json()["access_token"]
        except (requests.RequestException, KeyError) as exc:
            last_error = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt == retries or (
                status is not None and status not in TRANSIENT_STATUS_CODES
            ):
                break
            _backoff(attempt)
    raise RuntimeError(f"Could not obtain a CDSE access token: {last_error}")


def find_product(
    session: requests.Session,
    scene_id: str,
    *,
    retries: int = 3,
    timeout: tuple[int, int] = (60, 300),
) -> tuple[str, str]:
    """Return the CDSE UUID and product name matching a Sentinel-1 scene ID."""
    escaped_scene_id = scene_id.replace("'", "''")
    product_filter = (
        "Collection/Name eq 'SENTINEL-1' "
        f"and contains(Name,'{escaped_scene_id}') "
        "and Attributes/OData.CSC.StringAttribute/any("
        "attribute:attribute/Name eq 'productType' and "
        "attribute/OData.CSC.StringAttribute/Value eq 'GRD')"
    )
    url = (
        f"{CATALOGUE_URL}?$filter={quote(product_filter)}"
        "&$top=10&$select=Id,Name,ContentDate"
    )
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, timeout=timeout)
            response.raise_for_status()
            products = response.json().get("value", [])
            if not products:
                raise LookupError(f"No Sentinel-1 GRD product matched {scene_id}")
            # Prefer an exact product stem when more than one item is returned.
            product = next(
                (item for item in products if str(item["Name"]).startswith(scene_id)),
                products[0],
            )
            return str(product["Id"]), str(product["Name"])
        except (requests.RequestException, LookupError, KeyError) as exc:
            last_error = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt == retries or (
                status is not None and status not in TRANSIENT_STATUS_CODES
            ):
                break
            _backoff(attempt)
    raise RuntimeError(f"Could not find {scene_id} in the CDSE catalogue: {last_error}")


def download_scene(
    scene_id: str,
    output_dir: str | Path,
    *,
    username: str | None = None,
    password: str | None = None,
    retries: int = 6,
    chunk_size_mb: int = 4,
    timeout: tuple[int, int] = (60, 300),
) -> Path:
    """Download a Sentinel-1 GRD product as a ZIP file.

    Credentials are read from environment variables by default and are never
    stored in source code.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    product_uuid, product_name = find_product(session, scene_id, timeout=timeout)
    filename = product_name if product_name.lower().endswith(".zip") else f"{product_name}.zip"
    output_path = output_dir / filename
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path

    partial_path = output_path.with_suffix(output_path.suffix + ".part")
    url = f"{DOWNLOAD_URL}({product_uuid})/$value"
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            token = get_access_token(
                session,
                username=username,
                password=password,
                timeout=timeout,
            )
            with session.get(
                url,
                headers={"Authorization": f"Bearer {token}"},
                stream=True,
                timeout=timeout,
            ) as response:
                response.raise_for_status()
                expected_size = response.headers.get("Content-Length")
                with partial_path.open("wb") as destination:
                    for chunk in response.iter_content(chunk_size=chunk_size_mb * 1024**2):
                        if chunk:
                            destination.write(chunk)

            if not partial_path.exists() or partial_path.stat().st_size == 0:
                raise RuntimeError("CDSE returned an empty file.")
            if expected_size is not None and partial_path.stat().st_size != int(expected_size):
                raise RuntimeError(
                    f"Incomplete download: expected {expected_size} bytes, "
                    f"received {partial_path.stat().st_size}."
                )
            partial_path.replace(output_path)
            return output_path
        except (requests.RequestException, RuntimeError) as exc:
            last_error = exc
            partial_path.unlink(missing_ok=True)
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt == retries or (
                status is not None and status not in TRANSIENT_STATUS_CODES | {401}
            ):
                break
            _backoff(attempt)

    raise RuntimeError(f"Failed to download {scene_id}: {last_error}")
