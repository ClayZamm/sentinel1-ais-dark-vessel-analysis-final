#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from dark_vessel_analysis.inventory import (
    read_inventory,
    select_stratified_analysis_scenes,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select the balanced 80-scene thesis analysis sample."
    )
    parser.add_argument("inventory")
    parser.add_argument("output_csv")
    parser.add_argument("--relative-orbit", type=int, default=73)
    parser.add_argument("--slice-number", type=int, default=17)
    parser.add_argument("--per-group", type=int, default=10)
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()

    inventory = read_inventory(args.inventory)
    selected = select_stratified_analysis_scenes(
        inventory,
        relative_orbit=args.relative_orbit,
        slice_number=args.slice_number,
        scenes_per_season_period=args.per_group,
        random_seed=args.random_seed,
    )
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected.drop(columns="geometry", errors="ignore").to_csv(output, index=False)
    print(selected.groupby(["period", "season"]).size())
    print(f"Saved {len(selected)} scenes to {output}")


if __name__ == "__main__":
    main()
