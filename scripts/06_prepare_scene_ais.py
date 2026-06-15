#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dark_vessel_analysis.ais import read_scene_ais, save_scene_ais_vectors


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create scene-specific AIS point and trajectory GeoPackages."
    )
    parser.add_argument("scene_csv", help="CSV containing id and datetime_utc")
    parser.add_argument("ais_parquet_root")
    parser.add_argument("output_root")
    args = parser.parse_args()

    scenes = pd.read_csv(args.scene_csv)
    required = {"id", "datetime_utc"}
    if not required.issubset(scenes.columns):
        raise ValueError(f"scene_csv must contain {sorted(required)}")
    scenes["datetime_utc"] = pd.to_datetime(
        scenes["datetime_utc"], utc=True, errors="raise"
    )

    for row in scenes.itertuples(index=False):
        scene_id = str(row.id)
        scene_date = row.datetime_utc.strftime("%Y-%m-%d")
        ais = read_scene_ais(args.ais_parquet_root, scene_id, scene_date)
        output = Path(args.output_root) / scene_id / f"{scene_id}_ais.gpkg"
        save_scene_ais_vectors(ais, row.datetime_utc, output)
        print(f"Saved {scene_id}: {len(ais):,} pings")


if __name__ == "__main__":
    main()
