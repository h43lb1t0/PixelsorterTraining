# PixelsorterTraining

Desktop rating UI, pairwise ranking model training pipeline (DINOv2-Small + Two-Tower Scorer MLP), and ONNX inference CLI for recommending Pixelsorter parameters.

## Project Structure

- `main.py` — Entrypoint for the Tkinter tier-rating UI (`ui/` package)
- `ui/` — Modular rating app (`app.py`, `lightbox.py`, `manifest_store.py`, `thumbnails.py`, `theme.py`)
- `training/` — Dataset inspection, feature caching, Phase 1/2 ranking model training, and ONNX export
- `predict_params.py` — Standalone ONNX Runtime CLI for suggesting top parameter sets for a new image
- `manifest.example.jsonl` — Example format for `manifest.jsonl`

> Local dataset directories (`original/`, `sorted/`), `manifest.jsonl`, `cache/`, and generated `artifacts/` are gitignored.

## Usage

### 1. Rate image variations (UI)

```bash
uv run python main.py
```

Optional arguments: `--sorted-dir`, `--original-dir`, `--manifest`.

### 2. Run the training & ONNX export pipeline

```bash
uv run python -m training.run_pipeline --step all
```

Individual steps: `inspect`, `cache`, `phase1`, `phase2`, `export`.

### 3. Predict parameters for an image (ONNX)

```bash
uv run python predict_params.py path/to/image.jpg
uv run python predict_params.py path/to/image.jpg --top-k 5 --exclude-sort-by Lightness
uv run python predict_params.py path/to/image.jpg --top-k 1 --json
```
