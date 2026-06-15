#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from dark_vessel_analysis.ais import (
    filter_ais_archive,
    filter_daily_ais_to_scene_partitions,
)
from dark_vessel_analysis.inventory import read_inventory


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter Danish AIS CSV/ZIP files to Sentinel-1 scene partitions."
    )
    parser.add_argument("inventory", help="Sentinel-1 inventory Parquet/GeoPackage")
    parser.add_argument("output_root", help="Partitioned AIS Parquet output directory")
    parser.add_argument("inputs", nargs="+", help="Monthly ZIP archives or daily CSV files")
    parser.add_argument("--tolerance-minutes", type=int, default=15)
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    inventory = read_inventory(args.inventory)
    total = 0
    for input_value in args.inputs:
        path = Path(input_value)
        if path.suffix.lower() == ".zip":
            counts = filter_ais_archive(
                path,
                inventory,
                args.output_root,
                tolerance_minutes=args.tolerance_minutes,
                chunksize=args.chunksize,
                overwrite=args.overwrite,
            )
        elif path.suffix.lower() == ".csv":
            counts = filter_daily_ais_to_scene_partitions(
                path,
                inventory,
                args.output_root,
                tolerance_minutes=args.tolerance_minutes,
                chunksize=args.chunksize,
                overwrite=args.overwrite,
            )
        else:
            raise ValueError(f"Unsupported input: {path}")
        matched = sum(counts.values())
        total += matched
        print(f"{path.name}: retained {matched:,} scene-linked AIS records")
    print(f"Total retained records: {total:,}")


if __name__ == "__main__":
    main()
