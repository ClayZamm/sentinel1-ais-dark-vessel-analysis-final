"""Spatial association of YOLO vessel detections and AIS positions."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from .constants import (
    DEFAULT_DARK_CLUSTER_METRES,
    DEFAULT_PLAUSIBLE_MATCH_METRES,
    DEFAULT_STRONG_MATCH_METRES,
    DEFAULT_WORK_CRS,
)
from .utils import read_vector, write_vector


def _load(data):
    return data.copy() if isinstance(data, gpd.GeoDataFrame) else read_vector(data)


def match_detections_to_ais(
    detections,
    ais_points,
    *,
    output_path: str | Path | None = None,
    output_layer: str = "matched_detections",
    work_crs: str = DEFAULT_WORK_CRS,
    strong_threshold_metres: float = DEFAULT_STRONG_MATCH_METRES,
    plausible_threshold_metres: float = DEFAULT_PLAUSIBLE_MATCH_METRES,
    dark_cluster_metres: float = DEFAULT_DARK_CLUSTER_METRES,
    mmsi_column: str = "MMSI",
) -> tuple[gpd.GeoDataFrame, dict[str, int]]:
    """Match detections to AIS points and cluster unmatched detections.

    Distance calculations are explicitly performed in ``work_crs``. Each AIS
    point can be assigned to at most one model detection. Unmatched detection
    centroids within ``dark_cluster_metres`` are counted as one candidate dark
    vessel, which handles duplicates caused by overlapping inference tiles.
    """
    if strong_threshold_metres > plausible_threshold_metres:
        raise ValueError("strong threshold cannot exceed plausible threshold")

    detected = _load(detections)
    ais = _load(ais_points)
    if detected.crs is None or ais.crs is None:
        raise ValueError("Both detections and AIS points must have a CRS.")
    detected = detected[detected.geometry.notna() & ~detected.geometry.is_empty].copy()
    ais = ais[ais.geometry.notna() & ~ais.geometry.is_empty].copy()
    detected = detected.to_crs(work_crs).reset_index(drop=True)
    ais = ais.to_crs(work_crs).reset_index(drop=True)

    detected["det_id"] = np.arange(len(detected))
    original_geometry = detected.geometry.copy()
    detected_points = detected.copy()
    detected_points.geometry = detected_points.geometry.centroid
    detected_points = detected_points.rename_geometry("det_point")

    if ais.empty:
        matched = detected_points.copy()
        matched["ais_id"] = pd.NA
        matched["dist_m"] = np.nan
        if mmsi_column in ais.columns:
            matched[mmsi_column] = pd.NA
    else:
        ais["ais_id"] = np.arange(len(ais))
        join_columns = ["ais_id", "geometry"]
        if mmsi_column in ais.columns:
            join_columns.insert(1, mmsi_column)
        matched = gpd.sjoin_nearest(
            detected_points,
            ais[join_columns],
            how="left",
            max_distance=plausible_threshold_metres,
            distance_col="dist_m",
        )
        # An exact nearest-distance tie can duplicate a detection row. Retain
        # one deterministic AIS candidate before enforcing one AIS -> one detection.
        matched = (
            matched.sort_values(["det_id", "dist_m", "ais_id"], na_position="last")
            .drop_duplicates("det_id", keep="first")
            .reset_index(drop=True)
        )

    matched["match_tier"] = np.select(
        [
            matched["dist_m"].le(strong_threshold_metres),
            matched["dist_m"].le(plausible_threshold_metres),
        ],
        ["strong", "plausible"],
        default="unmatched",
    )
    matched["final_label"] = "unmatched"

    candidates = matched[matched["match_tier"].isin(["strong", "plausible"])].copy()
    candidates = candidates.sort_values("dist_m")
    if not candidates.empty:
        best_indices = candidates.drop_duplicates("ais_id", keep="first").index
        matched.loc[best_indices, "final_label"] = matched.loc[
            best_indices, "match_tier"
        ]
        duplicate_indices = candidates.index.difference(best_indices)
        matched.loc[duplicate_indices, "final_label"] = "duplicate_detection"

    matched["dark_id"] = pd.Series(pd.NA, index=matched.index, dtype="Int64")
    unmatched_indices = matched.index[matched["final_label"] == "unmatched"]
    if len(unmatched_indices):
        coordinates = np.array(
            [
                (geometry.x, geometry.y)
                for geometry in matched.loc[unmatched_indices, "det_point"]
            ]
        )
        labels = DBSCAN(eps=dark_cluster_metres, min_samples=1).fit_predict(
            coordinates
        )
        matched.loc[unmatched_indices, "dark_id"] = labels
    matched["dark_representative"] = False
    if len(unmatched_indices):
        representative_indices = (
            matched.loc[unmatched_indices]
            .groupby("dark_id", dropna=True)
            .head(1)
            .index
        )
        matched.loc[representative_indices, "dark_representative"] = True

    matched = matched.set_geometry(original_geometry)
    matched = matched.drop(columns=["index_right", "det_point"], errors="ignore")

    summary = {
        "total_detections": int(len(matched)),
        "strong": int((matched["final_label"] == "strong").sum()),
        "plausible": int((matched["final_label"] == "plausible").sum()),
        "unmatched_polygons": int((matched["final_label"] == "unmatched").sum()),
        "duplicate_detections": int(
            (matched["final_label"] == "duplicate_detection").sum()
        ),
        "dark_vessels": int(
            matched.loc[matched["final_label"] == "unmatched", "dark_id"].nunique()
        ),
    }

    if output_path is not None:
        write_vector(matched, output_path, layer=output_layer)
    return matched, summary
