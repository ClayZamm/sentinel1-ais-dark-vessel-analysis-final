#!/usr/bin/env python
from __future__ import annotations

import argparse

from dark_vessel_analysis.yolo import run_inference


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO inference on SAR tiles.")
    parser.add_argument("model_weights")
    parser.add_argument("tile_images")
    parser.add_argument("output_project")
    parser.add_argument("--run-name", default="ships")
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--iou", type=float, default=0.50)
    args = parser.parse_args()
    run_inference(
        args.model_weights,
        args.tile_images,
        args.output_project,
        run_name=args.run_name,
        confidence=args.confidence,
        iou=args.iou,
    )


if __name__ == "__main__":
    main()
