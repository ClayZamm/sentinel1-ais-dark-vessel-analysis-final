# Data directory

The raw AIS archives, Sentinel-1 products, processed rasters, model tiles, vector outputs, and Parquet datasets are intentionally excluded from Git.

Recommended local structure:

```text
data/
├── raw/
│   ├── ais_archives/
│   └── sentinel1_downloads/
├── interim/
│   ├── ais_parquet/
│   ├── normalized_sar/
│   └── yolo_tiles/
└── processed/
    ├── scene_vectors/
    └── final_results/
```
