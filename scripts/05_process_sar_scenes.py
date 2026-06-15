#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dark_vessel_analysis.sar import process_scene


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and preprocess selected Sentinel-1 scenes."
    )
    parser.add_argument("scene_csv", help="CSV containing an id column")
    parser.add_argument("normalization_csv")
    parser.add_argument("snap_graph")
    parser.add_argument("output_dir")
    parser.add_argument("download_dir")
    parser.add_argument("--gpt", default="gpt", help="Path to SNAP gpt executable")
    parser.add_argument("--keep-downloads", action="store_true")
    args = parser.parse_args()

    scenes = pd.read_csv(args.scene_csv)
    if "id" not in scenes:
        raise ValueError("scene_csv must contain an 'id' column")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for number, scene_id in enumerate(scenes["id"].astype(str), start=1):
        output_path = output_dir / f"{scene_id}_RGB_UINT8.tif"
        print(f"[{number}/{len(scenes)}] {scene_id}")
        process_scene(
            scene_id,
            output_path,
            normalization_csv=args.normalization_csv,
            graph_xml=args.snap_graph,
            download_dir=args.download_dir,
            gpt_executable=args.gpt,
            keep_download=args.keep_downloads,
        )


if __name__ == "__main__":
    main()
