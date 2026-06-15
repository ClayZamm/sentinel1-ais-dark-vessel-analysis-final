#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from dark_vessel_analysis.analysis import (
    add_analysis_columns,
    grouped_summary,
    mann_whitney_summary,
    save_standard_figures,
)
from dark_vessel_analysis.matching import match_detections_to_ais


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Match scene detections to AIS and run the final statistical analysis."
    )
    parser.add_argument("scene_csv", help="CSV containing id and datetime_utc")
    parser.add_argument("detections_root")
    parser.add_argument("ais_root")
    parser.add_argument("output_root")
    args = parser.parse_args()

    scenes = pd.read_csv(args.scene_csv)
    scenes["datetime_utc"] = pd.to_datetime(
        scenes["datetime_utc"], utc=True, errors="raise"
    )
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []

    for row in scenes.itertuples(index=False):
        scene_id = str(row.id)
        detections = (
            Path(args.detections_root) / scene_id / f"{scene_id}_detections.gpkg"
        )
        ais = Path(args.ais_root) / scene_id / f"{scene_id}_ais.gpkg"
        matched_output = output_root / scene_id / f"{scene_id}_matched.gpkg"
        if not detections.exists() or not ais.exists():
            print(f"Skipping {scene_id}: missing detection or AIS GeoPackage")
            continue
        _, summary = match_detections_to_ais(
            f"{detections}:yolo_detections",
            f"{ais}:ais_closest_points",
            output_path=matched_output,
        )
        rows.append({"scene_id": scene_id, "date": row.datetime_utc, **summary})
        print(f"{scene_id}: {summary}")

    raw_summary = pd.DataFrame(rows).sort_values("date")
    analysis = add_analysis_columns(raw_summary)
    analysis.to_csv(output_root / "scene_matching_summary.csv", index=False)
    grouped_summary(analysis).to_csv(
        output_root / "seasonal_period_summary.csv", index=False
    )
    statistics = mann_whitney_summary(analysis)
    (output_root / "mann_whitney_summary.json").write_text(
        json.dumps(statistics, indent=2), encoding="utf-8"
    )
    save_standard_figures(analysis, output_root / "figures")
    print(json.dumps(statistics, indent=2))


if __name__ == "__main__":
    main()
