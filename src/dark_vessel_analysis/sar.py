"""Sentinel-1 SNAP processing and standardized three-band image creation."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.ndimage import binary_dilation, uniform_filter

from .cdse import download_scene
from .constants import DEFAULT_TEXTURE_RADIUS_PIXELS, DEFAULT_WORK_CRS
from .utils import ensure_parent

BAND_NAMES = ("VV", "VH", "VV_texture_std")


def run_snap_graph(
    input_product: str | Path,
    output_dim: str | Path,
    *,
    graph_xml: str | Path,
    gpt_executable: str | Path = "gpt",
    threads: int = 8,
) -> Path:
    """Run an ESA SNAP graph and return the Beam-DIMAP ``.dim`` path."""
    output_dim = ensure_parent(output_dim)
    command = [
        str(gpt_executable),
        str(graph_xml),
        f"-Pinput={Path(input_product)}",
        f"-Poutput={output_dim}",
        "-q",
        str(threads),
    ]
    subprocess.run(command, check=True)
    if not output_dim.exists():
        raise FileNotFoundError(f"SNAP did not create {output_dim}")
    return output_dim


def linear_sigma0_to_db(array: np.ndarray, *, minimum: float = 1e-6) -> np.ndarray:
    """Convert linear sigma-zero values to dB while masking invalid pixels."""
    output = array.astype(np.float32, copy=True)
    output[output <= minimum] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        np.log10(output, out=output)
    output *= 10.0
    return output


def local_standard_deviation(
    array: np.ndarray,
    *,
    radius_pixels: int = DEFAULT_TEXTURE_RADIUS_PIXELS,
    minimum_valid_fraction: float = 0.48,
) -> np.ndarray:
    """Compute local standard deviation while ignoring NaN pixels.

    The thesis used a radius of two pixels, producing a 5 x 5 window. A
    minimum of 12 valid cells corresponds to 48% of that window.
    """
    if radius_pixels < 0:
        raise ValueError("radius_pixels must be non-negative")
    window_size = 2 * radius_pixels + 1
    valid = np.isfinite(array).astype(np.float32)
    values = np.where(np.isfinite(array), array, 0.0).astype(np.float32)

    count = uniform_filter(valid, size=window_size, mode="nearest") * window_size**2
    total = uniform_filter(values, size=window_size, mode="nearest") * window_size**2
    total_sq = (
        uniform_filter(values * values, size=window_size, mode="nearest")
        * window_size**2
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        mean = total / count
        variance = total_sq / count - mean * mean
    variance[variance < 0] = 0
    output = np.sqrt(variance).astype(np.float32)
    output[count < math.ceil(window_size**2 * minimum_valid_fraction)] = np.nan
    return output


def load_normalization_bounds(path: str | Path) -> dict[str, tuple[float, float]]:
    """Load median scene-level P2/P98 bounds for the three model bands."""
    table = pd.read_csv(path)
    medians = table.median(numeric_only=True)
    bounds: dict[str, tuple[float, float]] = {}
    for band in BAND_NAMES:
        lower_key = f"{band}_p2"
        upper_key = f"{band}_p98"
        if lower_key not in medians or upper_key not in medians:
            raise ValueError(f"Normalization table lacks {lower_key}/{upper_key}")
        lower = float(medians[lower_key])
        upper = float(medians[upper_key])
        if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
            raise ValueError(f"Invalid normalization bounds for {band}: {lower}, {upper}")
        bounds[band] = (lower, upper)
    return bounds


def _destination_grid(
    source: rasterio.io.DatasetReader,
    *,
    destination_crs: str,
    resolution: float,
):
    transform, width, height = calculate_default_transform(
        source.crs,
        destination_crs,
        source.width,
        source.height,
        *source.bounds,
        resolution=resolution,
    )
    return transform, width, height


def _reproject_float_array(
    array: np.ndarray,
    *,
    source_transform,
    source_crs,
    destination_transform,
    destination_crs,
    destination_width: int,
    destination_height: int,
) -> np.ndarray:
    destination = np.full(
        (destination_height, destination_width), np.nan, dtype=np.float32
    )
    reproject(
        source=array,
        destination=destination,
        src_transform=source_transform,
        src_crs=source_crs,
        dst_transform=destination_transform,
        dst_crs=destination_crs,
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=Resampling.nearest,
    )
    return destination


def create_standardized_product(
    snap_data_dir: str | Path,
    output_path: str | Path,
    normalization_csv: str | Path,
    *,
    destination_crs: str = DEFAULT_WORK_CRS,
    resolution_metres: float = 10.0,
    texture_radius_pixels: int = DEFAULT_TEXTURE_RADIUS_PIXELS,
    mask_buffer_metres: float = 70.0,
) -> Path:
    """Create the VV/VH/VV-texture uint8 GeoTIFF used by YOLO."""
    snap_data_dir = Path(snap_data_dir)
    vv_path = snap_data_dir / "Sigma0_VV.img"
    vh_path = snap_data_dir / "Sigma0_VH.img"
    if not vv_path.exists() or not vh_path.exists():
        raise FileNotFoundError(
            "Expected SNAP outputs Sigma0_VV.img and Sigma0_VH.img in "
            f"{snap_data_dir}"
        )

    with rasterio.open(vv_path) as vv_source:
        vv_db = linear_sigma0_to_db(vv_source.read(1))
        source_transform = vv_source.transform
        source_crs = vv_source.crs
        destination_transform, width, height = _destination_grid(
            vv_source,
            destination_crs=destination_crs,
            resolution=resolution_metres,
        )

    with rasterio.open(vh_path) as vh_source:
        if vh_source.crs != source_crs or vh_source.transform != source_transform:
            raise ValueError("SNAP VV and VH bands do not share the same grid.")
        vh_db = linear_sigma0_to_db(vh_source.read(1))

    vv_texture = local_standard_deviation(
        vv_db, radius_pixels=texture_radius_pixels
    )
    projected = {
        "VV": _reproject_float_array(
            vv_db,
            source_transform=source_transform,
            source_crs=source_crs,
            destination_transform=destination_transform,
            destination_crs=destination_crs,
            destination_width=width,
            destination_height=height,
        ),
        "VH": _reproject_float_array(
            vh_db,
            source_transform=source_transform,
            source_crs=source_crs,
            destination_transform=destination_transform,
            destination_crs=destination_crs,
            destination_width=width,
            destination_height=height,
        ),
        "VV_texture_std": _reproject_float_array(
            vv_texture,
            source_transform=source_transform,
            source_crs=source_crs,
            destination_transform=destination_transform,
            destination_crs=destination_crs,
            destination_width=width,
            destination_height=height,
        ),
    }

    bounds = load_normalization_bounds(normalization_csv)
    channels = []
    for band in BAND_NAMES:
        lower, upper = bounds[band]
        normalized = (np.clip(projected[band], lower, upper) - lower) / (upper - lower)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
        channels.append(np.round(normalized * 255).astype(np.uint8))

    stack = np.stack(channels)
    invalid_mask = ~np.isfinite(projected["VV"])
    pixel_size = max(abs(destination_transform.a), abs(destination_transform.e))
    dilation_pixels = max(0, math.ceil(mask_buffer_metres / pixel_size))
    if dilation_pixels:
        yy, xx = np.ogrid[
            -dilation_pixels : dilation_pixels + 1,
            -dilation_pixels : dilation_pixels + 1,
        ]
        circular_structure = xx**2 + yy**2 <= dilation_pixels**2
        invalid_mask = binary_dilation(invalid_mask, structure=circular_structure)
    stack[:, invalid_mask] = 0

    output_path = ensure_parent(output_path)
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 3,
        "dtype": "uint8",
        "crs": destination_crs,
        "transform": destination_transform,
        "compress": "deflate",
        "tiled": True,
    }
    with rasterio.open(output_path, "w", **profile) as destination:
        destination.write(stack)
        destination.set_band_description(1, "VV")
        destination.set_band_description(2, "VH")
        destination.set_band_description(3, "VV_texture_std")
    return output_path


def process_scene(
    scene_id: str,
    output_path: str | Path,
    *,
    normalization_csv: str | Path,
    graph_xml: str | Path,
    download_dir: str | Path,
    gpt_executable: str | Path = "gpt",
    destination_crs: str = DEFAULT_WORK_CRS,
    resolution_metres: float = 10.0,
    keep_download: bool = False,
) -> Path:
    """Download, preprocess, normalize, and save one Sentinel-1 scene."""
    output_path = Path(output_path)
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path

    product_zip = download_scene(scene_id, download_dir)
    try:
        with tempfile.TemporaryDirectory(prefix=f"snap_{scene_id[:12]}_") as work_dir:
            output_dim = Path(work_dir) / "sigma0.dim"
            run_snap_graph(
                product_zip,
                output_dim,
                graph_xml=graph_xml,
                gpt_executable=gpt_executable,
            )
            create_standardized_product(
                output_dim.with_suffix(".data"),
                output_path,
                normalization_csv,
                destination_crs=destination_crs,
                resolution_metres=resolution_metres,
            )
    finally:
        if not keep_download:
            product_zip.unlink(missing_ok=True)
    return output_path
