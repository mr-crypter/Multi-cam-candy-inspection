## multi-cam-candy-inspection

Lightweight, modular pipeline for multi-camera candy inspection. The pipeline covers synchronization, detection, embedding, tracking, calibration, triangulation, global association, classification, exporting, and visualization.

### Key features
- **Modular pipeline**: swap components via config
- **Multi-camera geometry**: calibration + triangulation
- **Global ID maintenance**: cross-view association
- **Export + demo**: CSV tracks and rendered videos

## Getting started

### Requirements
- **Python**: 3.11 recommended
- **OS**: Windows, macOS, or Linux
- **GPU (optional)**: CUDA/cuDNN for accelerated YOLO inference

### Installation
1) Create a virtual environment (recommended):
```bash
python -m venv .venv
.venv\\Scripts\\activate  # PowerShell on Windows
# source .venv/bin/activate  # macOS/Linux
```

2) Install dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

3) Verify imports:
```bash
python -m pytest -q tests/test_imports.py
```

## Data layout
Place your input videos and any annotation files under `data/`:
```
data/
  raw/               # input videos from each camera
    cam0.mp4
    cam1.mp4
    ...
  annotations/       # optional labels/metadata per frame or object
```

Notes:
- Ensure all camera videos cover overlapping time ranges for synchronization.
- Filenames are arbitrary; you configure paths and behavior in `config/config.yaml`.

## Configuration
Control the entire pipeline through `config/config.yaml`. Important fields:

- **data**
  - `raw_dir`: where raw videos live (default `data/raw`)
  - `annotations_dir`: where annotations live (default `data/annotations`)
- **sync**
  - `method`: synchronization strategy (e.g., `timestamp`)
  - `tolerance_ms`: allowed timestamp misalignment in milliseconds
- **detector**
  - `backend`: object detector backend (e.g., `yolo`)
  - `conf_threshold`, `iou_threshold`: detection filtering parameters
- **embedder**
  - `model`: embedding model name (e.g., `simple-cnn`)
  - `embedding_dim`: output embedding size
- **tracker**
  - `algorithm`: tracking algorithm (e.g., `kalman-sort`)
  - `max_age`, `min_hits`, `iou_threshold`: tracker tuning knobs
- **calibration**
  - `pattern`: calibration target (e.g., `chessboard`)
  - `pattern_size`: inner-corner grid size, e.g., `[9, 6]`
  - `square_size_mm`: real-world size per square
- **geometry**
  - `triangulation_method`: 3D reconstruction method (e.g., `DLT`)
- **association**
  - `method`: cross-view ID fusion (e.g., `reid-geometry`)
  - `distance_threshold`: association gating threshold
- **classifier**
  - `model`: downstream classifier (e.g., `rf`)
  - `n_estimators`: model hyperparameter
- **io**
  - `export_csv`: output path for tracks table (default `outputs/tracks.csv`)
- **viz**
  - `enabled`: overlay visualizations on frames
  - `show_ids`: draw track IDs
  - `save_debug`: directory for debug artifacts

## Run the pipeline
Use the main entry point with your config file:
```bash
python -m src.pipeline.main --config config/config.yaml
```

Outputs:
- **CSV**: `outputs/tracks.csv` with track IDs, timestamps, camera, boxes, etc.
- **Video**: see `outputs/demo.mp4` (and `outputs/demo_with_csv.mp4` sample) and any files saved by `viz`.

## Docker
Build and run in an isolated container:
```bash
docker build -t multi-cam-candy .
docker run --rm -v %CD%/data:/app/data -v %CD%/outputs:/app/outputs multi-cam-candy
```
Notes:
- Mount `data/` and `outputs/` so results persist on the host.
- For GPU on Linux with NVIDIA Docker: add `--gpus all` when running.

## Module overview
```
src/
  pipeline/       # Orchestrates full pipeline
  sync/           # Frame synchronization
  detector/       # YOLO-based detection wrapper
  embedder/       # Appearance feature extraction
  tracker/        # Per-camera multi-object tracker
  calib/          # Camera calibration utilities
  geometry/       # Triangulation & 3D geometry helpers
  association/    # Cross-view/global ID association
  classifier/     # Final product classification
  io/             # Exporters (CSV, etc.)
  viz/            # Demo rendering & overlays
  utils/          # Common helpers
```

## Development
- Format/lint as configured by your editor; keep functions small and explicit.
- Run unit checks:
```bash
python -m pytest -q tests/test_imports.py
```
- Try the demo outputs in `outputs/` to validate rendering.

## Troubleshooting
- **No detections appear**: lower `detector.conf_threshold`, verify model weights available.
- **Sync mismatch**: adjust `sync.tolerance_ms` or check timestamp sources.
- **Tracking flicker**: tune `tracker.max_age`, `tracker.min_hits`, and IoU thresholds.
- **Association errors**: increase `association.distance_threshold` or review embedding quality.
- **Export missing**: ensure `io.export_csv` path exists and is writable.

## License
MIT License. See included license file if provided by your repository setup.

## Citation
If you use this scaffold, please cite the repository and relevant detection/tracking libraries you integrate.
