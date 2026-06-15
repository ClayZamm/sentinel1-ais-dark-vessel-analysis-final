import geopandas as gpd
from shapely.geometry import Point, box

from dark_vessel_analysis.matching import match_detections_to_ais


def test_matching_enforces_one_detection_per_ais():
    detections = gpd.GeoDataFrame(
        {"geometry": [box(-5, -5, 5, 5), box(15, -5, 25, 5), box(990, -5, 1000, 5)]},
        crs="EPSG:32632",
    )
    ais = gpd.GeoDataFrame(
        {"MMSI": ["123"], "geometry": [Point(0, 0)]},
        crs="EPSG:32632",
    )
    matched, summary = match_detections_to_ais(
        detections,
        ais,
        strong_threshold_metres=100,
        plausible_threshold_metres=500,
        dark_cluster_metres=100,
    )
    assert summary["strong"] == 1
    assert summary["duplicate_detections"] == 1
    assert summary["dark_vessels"] == 1
    assert len(matched) == 3
