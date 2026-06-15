"""YOLO training/inference tiling and georeferencing of predictions."""

from __future__ import annotations

import math
import random
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from PIL import Image
from rasterio.windows import Window, bounds as window_bounds
from shapely.geometry import box

from .utils import ensure_parent


def _fixed_offsets(size: int, tile_size: int, stride: int) -> list[int]:
    offsets = list(range(0, max(size - tile_size + 1, 1), stride))
    if size > tile_size:
        final_offset = size - tile_size
        if not offsets or offsets[-1] != final_offset:
            offsets.append(final_offset)
    return sorted(set(offsets))


def tile_training_scene(
    raster_path: str | Path,
    labels_path: str | Path,
    output_root: str | Path,
    *,
    split: str,
    tile_size: int = 640,
    overlap_fraction: float = 0.2,
    class_id: int = 0,
    class_column: str | None = None,
    point_box_size_pixels: float = 12,
    minimum_box_size_pixels: float = 4,
    minimum_retained_area_fraction: float = 0.25,
    empty_tile_keep_probability: float = 0.3,
    random_seed: int = 42,
    bands: tuple[int, int, int] = (1, 2, 3),
    black_fraction_threshold: float = 0.98,
    low_variance_threshold: float = 3.0,
) -> dict[str, int]:
    """Tile one labelled scene into YOLO PNG and TXT files.

    The split is assigned at scene level by the calling script, preventing
    tiles from the same SAR acquisition appearing in both train and validation.
    """
    if split not in {"train", "val"}:
        raise ValueError("split must be 'train' or 'val'")
    if not 0 <= overlap_fraction < 1:
        raise ValueError("overlap_fraction must be in [0, 1)")
    if not 0 <= empty_tile_keep_probability <= 1:
        raise ValueError("empty_tile_keep_probability must be in [0, 1]")

    raster_path = Path(raster_path)
    labels = gpd.read_file(labels_path)
    output_root = Path(output_root)
    image_dir = output_root / "images" / split
    label_dir = output_root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{random_seed}:{raster_path.stem}")
    stride = max(1, int(round(tile_size * (1 - overlap_fraction))))

    counts = {
        "candidate": 0,
        "saved": 0,
        "empty_skipped": 0,
        "low_information_skipped": 0,
    }

    with rasterio.open(raster_path) as source:
        if source.crs is None:
            raise ValueError(f"Raster has no CRS: {raster_path}")
        if labels.crs is None:
            raise ValueError(f"Labels have no CRS: {labels_path}")
        if labels.crs != source.crs:
            labels = labels.to_crs(source.crs)
        labels = labels[labels.geometry.notna() & ~labels.geometry.is_empty].copy()
        spatial_index = labels.sindex if not labels.empty else None
        inverse_transform = ~source.transform

        for row_offset in _fixed_offsets(source.height, tile_size, stride):
            for column_offset in _fixed_offsets(source.width, tile_size, stride):
                counts["candidate"] += 1
                window = Window(column_offset, row_offset, tile_size, tile_size)
                array = source.read(list(bands), window=window, boundless=False)
                if array.shape[1:] != (tile_size, tile_size):
                    counts["low_information_skipped"] += 1
                    continue
                image = np.moveaxis(array, 0, -1).astype(np.uint8, copy=False)
                black_fraction = np.all(image <= 2, axis=2).mean()
                if (
                    black_fraction > black_fraction_threshold
                    or float(image.std()) < low_variance_threshold
                ):
                    counts["low_information_skipped"] += 1
                    continue

                left, bottom, right, top = window_bounds(window, source.transform)
                tile_geometry = box(left, bottom, right, top)
                if spatial_index is None:
                    candidates = labels.iloc[[]]
                else:
                    indices = list(spatial_index.intersection(tile_geometry.bounds))
                    candidates = labels.iloc[indices]
                    candidates = candidates[candidates.intersects(tile_geometry)]

                yolo_labels: list[str] = []
                for _, feature in candidates.iterrows():
                    geometry = feature.geometry
                    if geometry.geom_type == "Point":
                        pixel_x, pixel_y = inverse_transform * (geometry.x, geometry.y)
                        half_size = point_box_size_pixels / 2
                        xmin, xmax = pixel_x - half_size, pixel_x + half_size
                        ymin, ymax = pixel_y - half_size, pixel_y + half_size
                    else:
                        min_x, min_y, max_x, max_y = geometry.bounds
                        xmin, top_y = inverse_transform * (min_x, max_y)
                        xmax, bottom_y = inverse_transform * (max_x, min_y)
                        xmin, xmax = sorted((xmin, xmax))
                        ymin, ymax = sorted((top_y, bottom_y))

                    original_width = xmax - xmin
                    original_height = ymax - ymin
                    if original_width <= 0 or original_height <= 0:
                        continue
                    clipped_xmin = max(xmin, column_offset)
                    clipped_xmax = min(xmax, column_offset + tile_size)
                    clipped_ymin = max(ymin, row_offset)
                    clipped_ymax = min(ymax, row_offset + tile_size)
                    clipped_width = clipped_xmax - clipped_xmin
                    clipped_height = clipped_ymax - clipped_ymin
                    if (
                        clipped_width < minimum_box_size_pixels
                        or clipped_height < minimum_box_size_pixels
                    ):
                        continue
                    retained_fraction = (
                        clipped_width * clipped_height
                    ) / (original_width * original_height)
                    if retained_fraction < minimum_retained_area_fraction:
                        continue

                    local_xmin = clipped_xmin - column_offset
                    local_xmax = clipped_xmax - column_offset
                    local_ymin = clipped_ymin - row_offset
                    local_ymax = clipped_ymax - row_offset
                    x_center = (local_xmin + local_xmax) / (2 * tile_size)
                    y_center = (local_ymin + local_ymax) / (2 * tile_size)
                    width = (local_xmax - local_xmin) / tile_size
                    height = (local_ymax - local_ymin) / tile_size
                    detected_class = (
                        int(feature[class_column]) if class_column else class_id
                    )
                    yolo_labels.append(
                        f"{detected_class} {x_center:.6f} {y_center:.6f} "
                        f"{width:.6f} {height:.6f}"
                    )

                if not yolo_labels and rng.random() > empty_tile_keep_probability:
                    counts["empty_skipped"] += 1
                    continue

                tile_name = (
                    f"{raster_path.stem}__r{row_offset:05d}_c{column_offset:05d}"
                )
                Image.fromarray(image).save(image_dir / f"{tile_name}.png")
                (label_dir / f"{tile_name}.txt").write_text(
                    "\n".join(yolo_labels), encoding="utf-8"
                )
                counts["saved"] += 1

    return counts


def tile_inference_scene(
    raster_path: str | Path,
    output_image_dir: str | Path,
    tile_index_path: str | Path,
    *,
    tile_size: int = 640,
    overlap_pixels: int = 128,
    bands: tuple[int, int, int] = (1, 2, 3),
    pad_value: int = 0,
) -> pd.DataFrame:
    """Create padded inference tiles and save their geospatial metadata."""
    if tile_size <= 0 or not 0 <= overlap_pixels < tile_size:
        raise ValueError("Require tile_size > 0 and 0 <= overlap_pixels < tile_size")
    raster_path = Path(raster_path)
    output_image_dir = Path(output_image_dir)
    output_image_dir.mkdir(parents=True, exist_ok=True)
    tile_index_path = ensure_parent(tile_index_path)
    records: list[dict] = []

    with rasterio.open(raster_path) as source:
        if source.crs is None:
            raise ValueError(f"Raster has no CRS: {raster_path}")
        stride = tile_size - overlap_pixels
        row_count = math.ceil(max(1, source.height - overlap_pixels) / stride)
        column_count = math.ceil(max(1, source.width - overlap_pixels) / stride)

        for row_index in range(row_count):
            row_offset = row_index * stride
            if row_offset >= source.height:
                continue
            for column_index in range(column_count):
                column_offset = column_index * stride
                if column_offset >= source.width:
                    continue
                window_width = min(tile_size, source.width - column_offset)
                window_height = min(tile_size, source.height - row_offset)
                window = Window(
                    column_offset, row_offset, window_width, window_height
                )
                array = source.read(list(bands), window=window)
                if array.dtype != np.uint8:
                    array = np.clip(array, 0, 255).astype(np.uint8)
                padded = np.full(
                    (3, tile_size, tile_size), pad_value, dtype=np.uint8
                )
                padded[:, :window_height, :window_width] = array
                tile_name = (
                    f"{raster_path.stem}__r{row_offset:05d}_c{column_offset:05d}"
                )
                image_path = output_image_dir / f"{tile_name}.png"
                Image.fromarray(np.moveaxis(padded, 0, -1)).save(image_path)
                transform = source.window_transform(window)
                left, bottom, right, top = rasterio.windows.bounds(
                    window, source.transform
                )
                records.append(
                    {
                        "tile_name": tile_name,
                        "source_raster": str(raster_path),
                        "image_path": str(image_path),
                        "row_offset": row_offset,
                        "column_offset": column_offset,
                        "window_width": window_width,
                        "window_height": window_height,
                        "tile_size": tile_size,
                        "crs_epsg": source.crs.to_epsg(),
                        "crs_wkt": source.crs.to_wkt(),
                        "transform_a": transform.a,
                        "transform_b": transform.b,
                        "transform_c": transform.c,
                        "transform_d": transform.d,
                        "transform_e": transform.e,
                        "transform_f": transform.f,
                        "bounds_left": left,
                        "bounds_bottom": bottom,
                        "bounds_right": right,
                        "bounds_top": top,
                    }
                )

    index = pd.DataFrame(records)
    if index.empty:
        raise RuntimeError(f"No inference tiles were created from {raster_path}")
    if tile_index_path.suffix.lower() == ".parquet":
        index.to_parquet(tile_index_path, index=False)
    elif tile_index_path.suffix.lower() == ".csv":
        index.to_csv(tile_index_path, index=False)
    else:
        raise ValueError("tile_index_path must end with .parquet or .csv")
    return index


def predictions_to_geodataframe(
    prediction_label_dir: str | Path,
    tile_index_path: str | Path,
    *,
    clip_to_valid_window: bool = True,
) -> gpd.GeoDataFrame:
    """Convert tiled YOLO TXT predictions back to georeferenced polygons."""
    prediction_label_dir = Path(prediction_label_dir)
    tile_index_path = Path(tile_index_path)
    if tile_index_path.suffix.lower() == ".parquet":
        index = pd.read_parquet(tile_index_path)
    elif tile_index_path.suffix.lower() == ".csv":
        index = pd.read_csv(tile_index_path)
    else:
        raise ValueError("tile_index_path must end with .parquet or .csv")
    index = index.set_index("tile_name", drop=False)

    features: list[dict] = []
    first_record = index.iloc[0]
    output_crs = (
        f"EPSG:{int(first_record['crs_epsg'])}"
        if pd.notna(first_record["crs_epsg"])
        else first_record["crs_wkt"]
    )
    for label_path in sorted(prediction_label_dir.glob("*.txt")):
        if label_path.stem not in index.index:
            continue
        record = index.loc[label_path.stem]
        transform = Affine(
            record["transform_a"],
            record["transform_b"],
            record["transform_c"],
            record["transform_d"],
            record["transform_e"],
            record["transform_f"],
        )
        text = label_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        tile_size = int(record["tile_size"])
        window_width = int(record["window_width"])
        window_height = int(record["window_height"])

        for line_number, line in enumerate(text.splitlines(), start=1):
            values = line.split()
            if len(values) not in (5, 6):
                continue
            class_id, x_center, y_center, width, height = map(float, values[:5])
            confidence = float(values[5]) if len(values) == 6 else np.nan
            x_center *= tile_size
            y_center *= tile_size
            width *= tile_size
            height *= tile_size
            xmin, xmax = x_center - width / 2, x_center + width / 2
            ymin, ymax = y_center - height / 2, y_center + height / 2
            if clip_to_valid_window:
                xmin = np.clip(xmin, 0, window_width)
                xmax = np.clip(xmax, 0, window_width)
                ymin = np.clip(ymin, 0, window_height)
                ymax = np.clip(ymax, 0, window_height)
            if xmax <= xmin or ymax <= ymin:
                continue
            corners = [
                transform * (xmin, ymin),
                transform * (xmax, ymin),
                transform * (xmax, ymax),
                transform * (xmin, ymax),
            ]
            xs, ys = zip(*corners)
            features.append(
                {
                    "tile_name": label_path.stem,
                    "source_raster": record["source_raster"],
                    "class_id": int(class_id),
                    "confidence": confidence,
                    "line_number": line_number,
                    "geometry": box(min(xs), min(ys), max(xs), max(ys)),
                }
            )

    if features:
        return gpd.GeoDataFrame(features, geometry="geometry", crs=output_crs)
    return gpd.GeoDataFrame(
        columns=["tile_name", "source_raster", "class_id", "confidence", "line_number", "geometry"],
        geometry="geometry",
        crs=output_crs,
    )
