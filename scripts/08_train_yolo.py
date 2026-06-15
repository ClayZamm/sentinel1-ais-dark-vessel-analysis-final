#!/usr/bin/env python
from __future__ import annotations

import argparse

from dark_vessel_analysis.yolo import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the YOLOv11s ship detector.")
    parser.add_argument("data_yaml")
    parser.add_argument("output_project")
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--run-name", default="ship_yolo11s")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    metrics = train_model(
        args.data_yaml,
        args.output_project,
        model=args.model,
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    print(metrics)


if __name__ == "__main__":
    main()
