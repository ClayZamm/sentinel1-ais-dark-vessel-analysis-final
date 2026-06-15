#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dark_vessel_analysis.tiling import tile_inference_scene


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create georeferenced YOLO inference tiles for selected scenes."
    )
    parser.add_argument("scene_csv")
    parser.add_argument("rasters_dir")
    parser.add_argument("output_root")
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--overlap-pixels", type=int, default=128)
    args = parser.parse_args()

    scenes = pd.read_csv(args.scene_csv)
    output_root = Path(args.output_root)
    image_dir = output_root / "images"
    index_dir = output_root / "tile_indices"
    for scene_id in scenes["id"].astype(str):
        raster = Path(args.rasters_dir) / f"{scene_id}_RGB_UINT8.tif"
        index = index_dir / f"{scene_id}_tile_index.parquet"
        tile_inference_scene(
            raster,
            image_dir,
            index,
            tile_size=args.tile_size,
            overlap_pixels=args.overlap_pixels,
        )
        print(f"Tiled {scene_id}")


if __name__ == "__main__":
    main()
