#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dark_vessel_analysis.tiling import predictions_to_geodataframe


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert YOLO tile predictions to georeferenced scene vectors."
    )
    parser.add_argument("scene_csv")
    parser.add_argument("prediction_labels_dir")
    parser.add_argument("tile_indices_dir")
    parser.add_argument("output_root")
    args = parser.parse_args()

    scenes = pd.read_csv(args.scene_csv)
    for scene_id in scenes["id"].astype(str):
        index_path = Path(args.tile_indices_dir) / f"{scene_id}_tile_index.parquet"
        detections = predictions_to_geodataframe(
            args.prediction_labels_dir, index_path
        )
        output = Path(args.output_root) / scene_id / f"{scene_id}_detections.gpkg"
        output.parent.mkdir(parents=True, exist_ok=True)
        detections.to_file(output, layer="yolo_detections", driver="GPKG")
        print(f"{scene_id}: saved {len(detections)} detections")


if __name__ == "__main__":
    main()
