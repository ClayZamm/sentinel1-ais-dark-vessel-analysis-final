"""Sentinel-1 inventory construction and stratified scene selection."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from .constants import (
    DEFAULT_BBOX,
    DEFAULT_RANDOM_SEED,
    EVENT_DATE,
    SEASON_ORDER,
    STUDY_END_EXCLUSIVE,
    STUDY_START,
)
from .analysis import assign_period, assign_season
from .utils import ensure_parent


def build_sentinel1_inventory(
    output_path: str | Path,
    *,
    project_id: str | None = None,
    bbox: tuple[float, float, float, float] = DEFAULT_BBOX,
    start_date: str = STUDY_START,
    end_exclusive: str = STUDY_END_EXCLUSIVE,
    instrument_mode: str = "IW",
    require_vv: bool = True,
    require_vh: bool = True,
):
    """Query Google Earth Engine and save a geospatial Sentinel-1 inventory.

    ``end_exclusive`` follows Earth Engine semantics. The default value of
    2024-02-24 includes acquisitions made on 2024-02-23, matching the thesis.
    """
    try:
        import ee
        import geemap
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Install the Earth Engine extras with: pip install -e '.[earthengine]'"
        ) from exc

    try:
        ee.Initialize(project=project_id) if project_id else ee.Initialize()
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project_id) if project_id else ee.Initialize()

    min_lon, min_lat, max_lon, max_lat = bbox
    aoi = ee.Geometry.Rectangle(
        [min_lon, min_lat, max_lon, max_lat], proj=None, geodesic=False
    )

    collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(start_date, end_exclusive)
        .filter(ee.Filter.eq("instrumentMode", instrument_mode))
    )
    if require_vv:
        collection = collection.filter(
            ee.Filter.listContains("transmitterReceiverPolarisation", "VV")
        )
    if require_vh:
        collection = collection.filter(
            ee.Filter.listContains("transmitterReceiverPolarisation", "VH")
        )

    def image_to_feature(image):
        properties = {
            "id": image.id(),
            "system_index": image.get("system:index"),
            "datetime_utc": ee.Date(image.get("system:time_start")).format(
                "YYYY-MM-dd HH:mm:ss"
            ),
            "platform_number": image.get("platform_number"),
            "orbit_pass": image.get("orbitProperties_pass"),
            "relative_orbit": image.get("relativeOrbitNumber_start"),
            "slice_number": image.get("sliceNumber"),
            "instrument_mode": image.get("instrumentMode"),
            "product_type": image.get("productType"),
            "resolution_m": image.get("resolution"),
            "polarizations": image.get("transmitterReceiverPolarisation"),
        }
        return ee.Feature(image.geometry(), properties)

    features = ee.FeatureCollection(collection.map(image_to_feature))
    inventory = geemap.ee_to_gdf(features)
    inventory["datetime_utc"] = pd.to_datetime(
        inventory["datetime_utc"], utc=True, errors="coerce"
    )
    inventory = inventory.sort_values("datetime_utc").reset_index(drop=True)

    output_path = ensure_parent(output_path)
    if output_path.suffix.lower() == ".parquet":
        inventory.to_parquet(output_path, index=False)
    elif output_path.suffix.lower() == ".gpkg":
        inventory.to_file(output_path, layer="sentinel1_inventory", driver="GPKG")
    else:
        raise ValueError("Inventory output must end with .parquet or .gpkg")
    return inventory


def select_stratified_analysis_scenes(
    inventory,
    *,
    relative_orbit: int = 73,
    slice_number: int = 17,
    scenes_per_season_period: int = 10,
    event_date: pd.Timestamp = EVENT_DATE,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    """Select an equal seasonal sample before and after the event date.

    The thesis sample contains 10 scenes per meteorological season in each
    period, resulting in 80 scenes in total.
    """
    scenes = inventory.copy()
    scenes["datetime_utc"] = pd.to_datetime(
        scenes["datetime_utc"], utc=True, errors="coerce"
    )
    scenes = scenes.dropna(
        subset=["id", "datetime_utc", "relative_orbit", "slice_number"]
    )
    scenes = scenes[
        (pd.to_numeric(scenes["relative_orbit"]) == relative_orbit)
        & (pd.to_numeric(scenes["slice_number"]) == slice_number)
    ].copy()
    scenes["season"] = scenes["datetime_utc"].map(assign_season)
    scenes["period"] = scenes["datetime_utc"].map(
        lambda value: assign_period(value, event_date=event_date)
    )

    selected: list[pd.DataFrame] = []
    for period in ("pre", "post"):
        for season in SEASON_ORDER:
            subset = scenes[
                (scenes["period"] == period) & (scenes["season"] == season)
            ]
            if len(subset) < scenes_per_season_period:
                raise ValueError(
                    f"Need {scenes_per_season_period} scenes for {period}/{season}, "
                    f"but only {len(subset)} are available."
                )
            # The exploratory thesis notebook reset the same seed for every
            # season group. Retaining that behavior reproduces its sample.
            selected.append(
                subset.sample(n=scenes_per_season_period, random_state=random_seed)
            )

    result = pd.concat(selected, ignore_index=True)
    return result.sort_values("datetime_utc").reset_index(drop=True)


def read_inventory(path: str | Path):
    """Read a Parquet or GeoPackage inventory."""
    import geopandas as gpd

    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return gpd.read_parquet(path)
    if path.suffix.lower() == ".gpkg":
        return gpd.read_file(path, layer="sentinel1_inventory")
    raise ValueError("Inventory path must end with .parquet or .gpkg")
