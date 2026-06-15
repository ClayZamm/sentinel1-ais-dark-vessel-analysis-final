"""AIS filtering and scene-specific vector preparation."""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import LineString

from .constants import DEFAULT_AIS_TIME_TOLERANCE_MINUTES, DEFAULT_WORK_CRS
from .utils import ensure_parent

AIS_TIMESTAMP_COLUMN = "# Timestamp"
AIS_LONGITUDE_COLUMN = "Longitude"
AIS_LATITUDE_COLUMN = "Latitude"
AIS_MMSI_COLUMN = "MMSI"


def date_from_ais_filename(path: str | Path) -> str:
    """Extract ``YYYY-MM-DD`` from a Danish AIS daily filename."""
    name = Path(path).stem
    parts = name.split("-")
    if len(parts) < 4:
        raise ValueError(f"Could not parse a date from {Path(path).name}")
    date_text = "-".join(parts[-3:])
    return pd.Timestamp(date_text).strftime("%Y-%m-%d")


def _prepare_inventory(inventory) -> gpd.GeoDataFrame:
    scenes = inventory.copy()
    if scenes.crs is None:
        raise ValueError("The Sentinel-1 inventory has no CRS.")
    scenes = scenes.to_crs("EPSG:4326")
    scenes["datetime_utc"] = pd.to_datetime(
        scenes["datetime_utc"], utc=True, errors="coerce"
    )
    scenes = scenes.dropna(subset=["id", "datetime_utc", "geometry"])
    scenes["scene_date"] = scenes["datetime_utc"].dt.strftime("%Y-%m-%d")
    return scenes


def filter_daily_ais_to_scene_partitions(
    csv_path: str | Path,
    inventory,
    output_root: str | Path,
    *,
    tolerance_minutes: int = DEFAULT_AIS_TIME_TOLERANCE_MINUTES,
    chunksize: int = 1_000_000,
    overwrite: bool = False,
) -> dict[str, int]:
    """Filter one daily AIS CSV to Sentinel-1 scene time windows and footprints.

    Output is written directly as a partitioned Parquet dataset:
    ``date=YYYY-MM-DD/scene_id=<ID>/part-XXXXX.parquet``. Records are retained
    independently for each scene, avoiding the cross-scene deduplication in the
    exploratory notebook.
    """
    csv_path = Path(csv_path)
    output_root = Path(output_root)
    day = date_from_ais_filename(csv_path)
    scenes = _prepare_inventory(inventory)
    scenes = scenes[scenes["scene_date"] == day]
    if scenes.empty:
        return {}

    required = {
        AIS_TIMESTAMP_COLUMN,
        AIS_LONGITUDE_COLUMN,
        AIS_LATITUDE_COLUMN,
    }
    header = pd.read_csv(csv_path, nrows=0)
    missing = required.difference(header.columns)
    if missing:
        raise ValueError(f"{csv_path.name} is missing columns: {sorted(missing)}")

    partition_dirs: dict[str, Path] = {}
    for scene_id in scenes["id"]:
        partition = output_root / f"date={day}" / f"scene_id={scene_id}"
        if overwrite and partition.exists():
            shutil.rmtree(partition)
        partition.mkdir(parents=True, exist_ok=True)
        partition_dirs[str(scene_id)] = partition

    counts: defaultdict[str, int] = defaultdict(int)
    tolerance = pd.Timedelta(minutes=tolerance_minutes)

    for chunk_number, chunk in enumerate(
        pd.read_csv(csv_path, chunksize=chunksize, low_memory=False)
    ):
        chunk[AIS_TIMESTAMP_COLUMN] = pd.to_datetime(
            chunk[AIS_TIMESTAMP_COLUMN],
            dayfirst=True,
            utc=True,
            errors="coerce",
        )
        chunk[AIS_LONGITUDE_COLUMN] = pd.to_numeric(
            chunk[AIS_LONGITUDE_COLUMN], errors="coerce"
        )
        chunk[AIS_LATITUDE_COLUMN] = pd.to_numeric(
            chunk[AIS_LATITUDE_COLUMN], errors="coerce"
        )
        chunk = chunk.dropna(
            subset=[AIS_TIMESTAMP_COLUMN, AIS_LONGITUDE_COLUMN, AIS_LATITUDE_COLUMN]
        )
        if chunk.empty:
            continue

        points = gpd.GeoDataFrame(
            chunk,
            geometry=gpd.points_from_xy(
                chunk[AIS_LONGITUDE_COLUMN], chunk[AIS_LATITUDE_COLUMN]
            ),
            crs="EPSG:4326",
        )

        for scene in scenes.itertuples(index=False):
            start = scene.datetime_utc - tolerance
            end = scene.datetime_utc + tolerance
            time_subset = points[
                points[AIS_TIMESTAMP_COLUMN].between(start, end, inclusive="both")
            ]
            if time_subset.empty:
                continue
            matched = time_subset[time_subset.within(scene.geometry)].copy()
            if matched.empty:
                continue

            matched = matched.drop(columns="geometry")
            matched["scene_id"] = scene.id
            matched["scene_time_utc"] = scene.datetime_utc
            matched = matched.drop_duplicates()

            scene_id = str(scene.id)
            output = partition_dirs[scene_id] / f"part-{chunk_number:05d}.parquet"
            matched.to_parquet(output, index=False)
            counts[scene_id] += len(matched)

    return dict(counts)


def filter_ais_archive(
    archive_path: str | Path,
    inventory,
    output_root: str | Path,
    *,
    tolerance_minutes: int = DEFAULT_AIS_TIME_TOLERANCE_MINUTES,
    chunksize: int = 1_000_000,
    overwrite: bool = False,
) -> dict[str, int]:
    """Extract a monthly ZIP archive temporarily and filter each daily CSV."""
    archive_path = Path(archive_path)
    totals: defaultdict[str, int] = defaultdict(int)
    with tempfile.TemporaryDirectory(prefix="ais_filter_") as temp_dir:
        with zipfile.ZipFile(archive_path) as archive:
            csv_members = [
                member for member in archive.namelist() if member.lower().endswith(".csv")
            ]
            archive.extractall(temp_dir, members=csv_members)

        for csv_path in sorted(Path(temp_dir).rglob("*.csv")):
            counts = filter_daily_ais_to_scene_partitions(
                csv_path,
                inventory,
                output_root,
                tolerance_minutes=tolerance_minutes,
                chunksize=chunksize,
                overwrite=overwrite,
            )
            for scene_id, count in counts.items():
                totals[scene_id] += count
    return dict(totals)


def read_scene_ais(
    parquet_root: str | Path, scene_id: str, scene_date: str
) -> pd.DataFrame:
    """Read all Parquet parts for one scene partition."""
    partition = (
        Path(parquet_root) / f"date={scene_date}" / f"scene_id={scene_id}"
    )
    files = sorted(partition.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No AIS Parquet files found in {partition}")
    return pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)


def prepare_scene_ais_vectors(
    ais: pd.DataFrame,
    scene_time: pd.Timestamp,
    *,
    work_crs: str = DEFAULT_WORK_CRS,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Create all pings, closest-per-MMSI points, and vessel trajectories."""
    data = ais.copy()
    data[AIS_TIMESTAMP_COLUMN] = pd.to_datetime(
        data[AIS_TIMESTAMP_COLUMN], utc=True, errors="coerce"
    )
    data[AIS_LONGITUDE_COLUMN] = pd.to_numeric(
        data[AIS_LONGITUDE_COLUMN], errors="coerce"
    )
    data[AIS_LATITUDE_COLUMN] = pd.to_numeric(
        data[AIS_LATITUDE_COLUMN], errors="coerce"
    )
    required = [
        AIS_TIMESTAMP_COLUMN,
        AIS_LONGITUDE_COLUMN,
        AIS_LATITUDE_COLUMN,
        AIS_MMSI_COLUMN,
    ]
    data = data.dropna(subset=required)
    data[AIS_MMSI_COLUMN] = data[AIS_MMSI_COLUMN].astype(str)

    all_points = gpd.GeoDataFrame(
        data,
        geometry=gpd.points_from_xy(
            data[AIS_LONGITUDE_COLUMN], data[AIS_LATITUDE_COLUMN]
        ),
        crs="EPSG:4326",
    ).to_crs(work_crs)

    scene_time = pd.Timestamp(scene_time)
    if scene_time.tzinfo is None:
        scene_time = scene_time.tz_localize("UTC")
    else:
        scene_time = scene_time.tz_convert("UTC")
    closest = all_points.copy()
    closest["time_diff_s"] = (
        closest[AIS_TIMESTAMP_COLUMN] - scene_time
    ).abs().dt.total_seconds()
    closest_indices = closest.groupby(AIS_MMSI_COLUMN)["time_diff_s"].idxmin()
    closest = closest.loc[closest_indices].sort_values(AIS_MMSI_COLUMN).reset_index(drop=True)

    records = []
    for mmsi, group in all_points.groupby(AIS_MMSI_COLUMN):
        group = group.sort_values(AIS_TIMESTAMP_COLUMN)
        coordinates = [(geometry.x, geometry.y) for geometry in group.geometry]
        if len(coordinates) < 2:
            continue
        records.append(
            {
                AIS_MMSI_COLUMN: mmsi,
                "n_points": len(coordinates),
                "start_time": group[AIS_TIMESTAMP_COLUMN].iloc[0],
                "end_time": group[AIS_TIMESTAMP_COLUMN].iloc[-1],
                "geometry": LineString(coordinates),
            }
        )
    if records:
        trajectories = gpd.GeoDataFrame(records, geometry="geometry", crs=work_crs)
    else:
        trajectories = gpd.GeoDataFrame(
            columns=[AIS_MMSI_COLUMN, "n_points", "start_time", "end_time", "geometry"],
            geometry="geometry",
            crs=work_crs,
        )
    return all_points, closest, trajectories


def save_scene_ais_vectors(
    ais: pd.DataFrame,
    scene_time: pd.Timestamp,
    output_gpkg: str | Path,
    *,
    work_crs: str = DEFAULT_WORK_CRS,
) -> Path:
    """Save the three scene AIS layers to one GeoPackage."""
    output_gpkg = ensure_parent(output_gpkg)
    all_points, closest, trajectories = prepare_scene_ais_vectors(
        ais, scene_time, work_crs=work_crs
    )
    all_points.to_file(output_gpkg, layer="ais_points", driver="GPKG")
    closest.to_file(output_gpkg, layer="ais_closest_points", driver="GPKG")
    if not trajectories.empty:
        trajectories.to_file(output_gpkg, layer="ais_trajectories", driver="GPKG")
    return output_gpkg


def filter_points_on_valid_raster(
    raster_path: str | Path,
    points: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Remove AIS points falling on fully black pixels in the 3-band product."""
    with rasterio.open(raster_path) as source:
        raster_points = points.to_crs(source.crs)
        image = source.read()
        rows, columns = rasterio.transform.rowcol(
            source.transform, raster_points.geometry.x, raster_points.geometry.y
        )

    black = np.all(image == 0, axis=0)
    rows = np.asarray(rows)
    columns = np.asarray(columns)
    inside = (
        (rows >= 0)
        & (rows < black.shape[0])
        & (columns >= 0)
        & (columns < black.shape[1])
    )
    keep = np.zeros(len(raster_points), dtype=bool)
    keep[inside] = ~black[rows[inside], columns[inside]]
    return raster_points.loc[keep].copy()
