"""Global percentile normalization statistics computed in Earth Engine."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .analysis import assign_season
from .constants import DEFAULT_TEXTURE_RADIUS_PIXELS, SEASON_ORDER
from .utils import ensure_parent

DEFAULT_EXCLUDED_ORBIT_SLICES = (
    (73, 19),
    (66, 15),
    (117, 3),
    (168, 12),
    (168, 15),
)


def compute_normalization_statistics(
    inventory_path: str | Path,
    aoi_vector_path: str | Path,
    output_csv: str | Path,
    *,
    project_id: str | None = None,
    n_per_season: int = 200,
    random_seed: int = 26,
    scale: int = 10,
    tile_scale: int = 4,
    texture_radius_pixels: int = DEFAULT_TEXTURE_RADIUS_PIXELS,
    scene_orbit_column: str = "relative_orbit",
    scene_slice_column: str = "slice_number",
    polygon_orbit_column: str = "rel_orb",
    polygon_slice_column: str = "sli_num",
    excluded_orbit_slices: tuple[tuple[int, int], ...] = DEFAULT_EXCLUDED_ORBIT_SLICES,
) -> pd.DataFrame:
    """Compute per-scene P2/P98 statistics for VV, VH, and VV texture.

    Sampling is stratified to 200 scenes per meteorological season by default,
    giving the 800-scene sample described in the thesis.
    """
    try:
        import ee
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Install the Earth Engine extras with: pip install -e '.[earthengine]'"
        ) from exc

    ee.Initialize(project=project_id) if project_id else ee.Initialize()

    scenes = gpd.read_parquet(inventory_path)
    scenes["datetime_utc"] = pd.to_datetime(
        scenes["datetime_utc"], utc=True, errors="coerce"
    )
    scenes[scene_orbit_column] = pd.to_numeric(
        scenes[scene_orbit_column], errors="coerce"
    ).astype("Int64")
    scenes[scene_slice_column] = pd.to_numeric(
        scenes[scene_slice_column], errors="coerce"
    ).astype("Int64")
    scenes = scenes.dropna(
        subset=["id", "datetime_utc", scene_orbit_column, scene_slice_column]
    ).copy()
    scenes = scenes[scenes[scene_slice_column] != 0]
    excluded = set(excluded_orbit_slices)
    scene_keys = list(
        zip(
            scenes[scene_orbit_column].astype(int),
            scenes[scene_slice_column].astype(int),
        )
    )
    scenes = scenes[[key not in excluded for key in scene_keys]].copy()
    scenes["season"] = scenes["datetime_utc"].map(assign_season)

    polygons = gpd.read_file(aoi_vector_path).to_crs("EPSG:4326")
    polygons[polygon_orbit_column] = pd.to_numeric(
        polygons[polygon_orbit_column], errors="coerce"
    ).astype("Int64")
    polygons[polygon_slice_column] = pd.to_numeric(
        polygons[polygon_slice_column], errors="coerce"
    ).astype("Int64")
    polygons = polygons.dropna(
        subset=[polygon_orbit_column, polygon_slice_column, "geometry"]
    )
    aoi_lookup = {
        (int(row[polygon_orbit_column]), int(row[polygon_slice_column])): ee.Geometry(
            row.geometry.__geo_interface__
        )
        for _, row in polygons.iterrows()
    }

    scenes["orbit_slice"] = list(
        zip(
            scenes[scene_orbit_column].astype(int),
            scenes[scene_slice_column].astype(int),
        )
    )
    scenes = scenes[scenes["orbit_slice"].isin(aoi_lookup)].copy()

    samples = []
    for season in SEASON_ORDER:
        subset = scenes[scenes["season"] == season]
        if len(subset) < n_per_season:
            raise ValueError(
                f"Need {n_per_season} scenes for {season}, but only {len(subset)} are available."
            )
        samples.append(subset.sample(n=n_per_season, random_state=random_seed))
    sampled = pd.concat(samples, ignore_index=True)

    kernel = ee.Kernel.square(radius=texture_radius_pixels, units="pixels")
    reducer = ee.Reducer.percentile([2, 98])
    rows: list[dict] = []

    for position, row in sampled.iterrows():
        scene_id = str(row["id"]).strip()
        scene_index = scene_id.split("/")[-1]
        orbit = int(row[scene_orbit_column])
        slice_number = int(row[scene_slice_column])
        aoi = aoi_lookup[(orbit, slice_number)]

        image = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filter(ee.Filter.eq("system:index", scene_index))
            .first()
        )
        vv_vh = image.select(["VV", "VH"]).clip(aoi)
        texture = (
            vv_vh.select("VV")
            .reduceNeighborhood(reducer=ee.Reducer.stdDev(), kernel=kernel)
            .rename("VV_texture_std")
        )
        values = (
            vv_vh.addBands(texture)
            .reduceRegion(
                reducer=reducer,
                geometry=aoi,
                scale=scale,
                tileScale=tile_scale,
                maxPixels=1e13,
            )
            .getInfo()
            or {}
        )
        rows.append(
            {
                "scene_index": scene_index,
                "datetime_utc": row["datetime_utc"].isoformat(),
                "season": row["season"],
                "relative_orbit": orbit,
                "slice_number": slice_number,
                "texture_radius_pixels": texture_radius_pixels,
                "texture_window_size": 2 * texture_radius_pixels + 1,
                "VV_p2": values.get("VV_p2", np.nan),
                "VV_p98": values.get("VV_p98", np.nan),
                "VH_p2": values.get("VH_p2", np.nan),
                "VH_p98": values.get("VH_p98", np.nan),
                "VV_texture_std_p2": values.get("VV_texture_std_p2", np.nan),
                "VV_texture_std_p98": values.get("VV_texture_std_p98", np.nan),
            }
        )
        if (position + 1) % 25 == 0:
            print(f"Computed {position + 1}/{len(sampled)} scenes")

    result = pd.DataFrame(rows)
    output_csv = ensure_parent(output_csv)
    result.to_csv(output_csv, index=False)
    return result
