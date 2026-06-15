# Sentinel-1 SAR and AIS Candidate Dark-Vessel Analysis

Code used for the thesis **“A Post-2022 Rise in Candidate Dark Vessel Occurrence Detected Using Sentinel-1 SAR and AIS.”** The workflow combines Sentinel-1 GRD imagery, historical AIS records, a YOLOv11s vessel detector, spatial SAR–AIS matching, and scene-level statistical comparison.


Create a local credentials file:

```bash
cp .env.example .env
```

Then add the current Copernicus Data Space credentials to `.env`. The file is excluded by `.gitignore`.

## Method represented by the code

- Study period: **24 February 2020 to 23 February 2024**.
- Temporal breakpoint: **24 February 2022**; scenes on that date are post-event.
- AIS filtering: Sentinel-1 footprint and **±15 minutes** around acquisition.
- Image bands: VV backscatter, VH backscatter, and 5 × 5 VV local standard deviation.
- Global normalization: median P2/P98 values from 800 scenes, stratified as 200 per season.
- Analysis sample: relative orbit 73, slice 17, with 10 scenes per season in each period.
- YOLO tile size: 640 pixels.
- AIS association: strong ≤300 m, plausible ≤500 m.
- Candidate dark-vessel duplicate clustering: 100 m.

## Repository structure

```text
├── src/dark_vessel_analysis/   Reusable processing functions
├── scripts/                    Numbered command-line workflow
├── tests/                      Automated checks for core logic
├── workflows/                  Location for the required SNAP XML graph
├── models/                     Model card, training results, and final weights
├── docs/thesis.pdf             Thesis describing the complete method
├── data/                       Local data structure; large files are ignored
├── .env.example                Credential variable names only
└── MIGRATION_NOTES.md          Mapping from original files to cleaned code
```

## Installation

Python 3.10 or later is required. A fresh environment is recommended.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[all]"
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[all]"
```

The SAR processing stage also requires ESA SNAP and its `gpt` executable.

```

The repository includes [`models/MODEL_CARD.md`](models/MODEL_CARD.md), which documents the model inputs, training dataset, validation metrics, limitations, and intended use. The supplied epoch-level training log is stored as `models/training_results.csv`.

## Workflow

All scripts expose their options through `--help`. The commands below show the intended order.

### 1. Build the Sentinel-1 inventory

```bash
python scripts/01_build_inventory.py \
  data/interim/sentinel1_inventory.parquet \
  --project-id YOUR_EARTH_ENGINE_PROJECT
```


### 2. Filter monthly AIS archives

```bash
python scripts/02_filter_ais.py \
  data/interim/sentinel1_inventory.parquet \
  data/interim/ais_parquet \
  data/raw/ais_archives/aisdk-2020-02.zip \
  data/raw/ais_archives/aisdk-2020-03.zip
```

The implementation reads large CSV files in chunks and writes directly to:

```text
date=YYYY-MM-DD/scene_id=S1.../part-XXXXX.parquet
```

Raw AIS files are never deleted or overwritten.

### 3. Compute normalization statistics

```bash
python scripts/03_compute_normalization.py \
  data/interim/sentinel1_inventory.parquet \
  data/raw/water_shapes_by_orbit_slice.gpkg \
  data/interim/s1_normalization_percentiles.csv \
  --project-id YOUR_EARTH_ENGINE_PROJECT
```

The AOI vector must contain the orbit and slice fields used by the original workflow (`rel_orb` and `sli_num` by default).

### 4. Select the balanced 80-scene analysis sample

```bash
python scripts/04_select_analysis_scenes.py \
  data/interim/sentinel1_inventory.parquet \
  data/interim/analysis_scenes.csv
```

### 5. Download and process Sentinel-1 scenes

```bash
python scripts/05_process_sar_scenes.py \
  data/interim/analysis_scenes.csv \
  data/interim/s1_normalization_percentiles.csv \
  workflows/sentinel1_grd_preprocessing.xml \
  data/interim/normalized_sar \
  data/raw/sentinel1_downloads \
  --gpt "C:/Program Files/esa-snap/bin/gpt.exe"
```

### 6. Prepare scene-specific AIS vectors

```bash
python scripts/06_prepare_scene_ais.py \
  data/interim/analysis_scenes.csv \
  data/interim/ais_parquet \
  data/interim/scene_vectors
```

Each scene is stored in one GeoPackage containing `ais_points`, `ais_closest_points`, and, where available, `ais_trajectories`.

### 7. Build the labelled YOLO dataset

The manually checked ship annotation files are expected beneath a scene-based labels directory. The default template is:

```text
<labels_root>/<scene_id>/<scene_id>_ship_labels.shp
```

```bash
python scripts/07_build_yolo_dataset.py \
  data/interim/normalized_sar \
  data/raw/manual_ship_labels \
  data/interim/yolo_dataset
```

Training and validation are split by complete source scene, not by individual tile.

### 8. Train YOLOv11s

```bash
python scripts/08_train_yolo.py \
  data/interim/yolo_dataset/data.yaml \
  outputs/yolo_runs
```

The default model is `yolo11s.pt`, matching the thesis. It can be replaced through `--model` when reproducing a different experiment.

### 9. Tile the analysis scenes and run inference

```bash
python scripts/09_tile_inference_scenes.py \
  data/interim/analysis_scenes.csv \
  data/interim/normalized_sar \
  data/interim/inference

python scripts/10_run_yolo_inference.py \
  outputs/yolo_runs/ship_yolo11s/weights/best.pt \
  data/interim/inference/images \
  outputs/yolo_predictions
```

### 10. Convert predictions back to map coordinates

```bash
python scripts/11_georeference_predictions.py \
  data/interim/analysis_scenes.csv \
  outputs/yolo_predictions/ships/labels \
  data/interim/inference/tile_indices \
  data/interim/scene_vectors
```

### 11. Match detections to AIS and run the final analysis

```bash
python scripts/12_match_and_analyze.py \
  data/interim/analysis_scenes.csv \
  data/interim/scene_vectors \
  data/interim/scene_vectors \
  outputs/final_analysis
```

This produces scene-level matching tables, seasonal summaries, the Mann–Whitney U result, matched GeoPackages, and standard figures.

## Testing

```bash
pytest
```

## Reproducibility limitations


The code records the processing assumptions from the thesis, but exact reproduction still requires those inputs and the source datasets.

## License

No software license has been selected. Add a license before inviting external reuse or contributions.
