#!/usr/bin/env python
from __future__ import annotations

import argparse

from dark_vessel_analysis.inventory import build_sentinel1_inventory


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Sentinel-1 scene inventory.")
    parser.add_argument("output", help="Output .parquet or .gpkg path")
    parser.add_argument("--project-id", default=None, help="Google Earth Engine project ID")
    args = parser.parse_args()
    inventory = build_sentinel1_inventory(args.output, project_id=args.project_id)
    print(f"Saved {len(inventory)} scenes to {args.output}")


if __name__ == "__main__":
    main()
