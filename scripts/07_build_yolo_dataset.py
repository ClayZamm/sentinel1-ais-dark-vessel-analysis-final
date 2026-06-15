#!/usr/bin/env python
from __future__ import annotations

import argparse
import random
from pathlib import Path

from dark_vessel_analysis.tiling import tile_training_scene


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tile labelled SAR scenes into a scene-separated YOLO dataset."
    )
    parser.add_argument("rasters_dir")
    parser.add_argument("labels_root")
    parser.add_argument("output_root")
    parser.add_argument(
        "--label-template",
        default="{scene_id}/{scene_id}_ship_labels.shp",
        help="Path below labels_root; may contain {scene_id}",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=27)
    parser.add_argument("--tile-seed", type=int, default=42)
    args = parser.parse_args()

    rasters = sorted(Path(args.rasters_dir).glob("*_RGB_UINT8.tif"))
    if not rasters:
        raise FileNotFoundError(f"No *_RGB_UINT8.tif files found in {args.rasters_dir}")
    scene_ids = [path.name.removesuffix("_RGB_UINT8.tif") for path in rasters]
    rng = random.Random(args.split_seed)
    validation_count = max(1, round(len(scene_ids) * args.validation_fraction))
    validation_scenes = set(rng.sample(scene_ids, validation_count))

    for raster_path, scene_id in zip(rasters, scene_ids, strict=True):
        labels_path = Path(args.labels_root) / args.label_template.format(
            scene_id=scene_id
        )
        if not labels_path.exists():
            print(f"Skipping {scene_id}: missing labels {labels_path}")
            continue
        split = "val" if scene_id in validation_scenes else "train"
        counts = tile_training_scene(
            raster_path,
            labels_path,
            args.output_root,
            split=split,
            random_seed=args.tile_seed,
        )
        print(f"{scene_id} -> {split}: {counts}")

    output_root = Path(args.output_root).resolve()
    data_yaml = output_root / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {output_root.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: ship",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Saved dataset configuration to {data_yaml}")


if __name__ == "__main__":
    main()
