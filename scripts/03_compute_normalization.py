#!/usr/bin/env python
from __future__ import annotations

import argparse

from dark_vessel_analysis.normalization import compute_normalization_statistics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute global Sentinel-1 P2/P98 normalization statistics."
    )
    parser.add_argument("inventory")
    parser.add_argument("aoi_vectors", help="Orbit/slice water AOI vector dataset")
    parser.add_argument("output_csv")
    parser.add_argument("--project-id", default=None)
    parser.add_argument("--n-per-season", type=int, default=200)
    parser.add_argument("--random-seed", type=int, default=26)
    args = parser.parse_args()
    result = compute_normalization_statistics(
        args.inventory,
        args.aoi_vectors,
        args.output_csv,
        project_id=args.project_id,
        n_per_season=args.n_per_season,
        random_seed=args.random_seed,
    )
    print(f"Saved {len(result)} scene statistics to {args.output_csv}")


if __name__ == "__main__":
    main()
