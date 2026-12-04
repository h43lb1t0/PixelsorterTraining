# PixelsorterTraining

> A vibe-coded helper project for [PixelsorterClassLib](https://github.com/h43lb1t0/PixelsorterClassLib) and [PixelsorterApp](https://github.com/h43lb1t0/PixelsorterApp).

End-to-end toolchain for curating, training, exporting, and running a pairwise ranking model that recommends **Pixelsorter** parameters for any input image.

It consists of four parts:
1. **Training Data Generator** (`Program.cs`) — C# entrypoint intended to be used inside the console app in [PixelsorterClassLib](https://github.com/h43lb1t0/PixelsorterClassLib) to batch-render random Pixelsorter variations and their parameter JSONs. It lives here rather than in `PixelsorterClassLib` because it is only used for generating training data.
2. **Tier-Rating Desktop UI** (`main.py`, `ui/`) — Fast Tkinter interface for rating rendered Pixelsorter variations (`Tier 0`–`3`) into `manifest.jsonl`.
3. **Training & ONNX Export Pipeline** (`training/`) — Extracts frozen DINOv2-Small embeddings and 38 low-level image statistics, trains a Two-Tower Scorer MLP ensemble with LambdaRank-weighted pairwise ranking loss, and exports verified ONNX models (`encoder.onnx` + `scorer.onnx`) plus C# parity specs.
4. **Standalone ONNX Inference CLI** (`predict_params.py`) — Suggests diverse top parameter sets for a new image using only ONNX Runtime (no PyTorch required at inference time).


**Model weights at Huggingface**
[h43lb1t0/PixelsorterParamScorrer](https://huggingface.co/h43lb1t0/PixelsorterParamScorrer)

---

## Requirements & Setup

- **Python**: `>= 3.13`
- **Package manager**: [`uv`](https://docs.astral.sh/uv/)
- **GPU (optional)**: Configured in `pyproject.toml` to pull CUDA-enabled PyTorch (`cu130`) for fast feature extraction and training.

Install dependencies:

```bash
uv sync
```

---

## Project Structure

```text
PixelsorterTraining/
├── Program.cs                  # C# data generator (drop into PixelsorterClassLib's console app)
├── main.py                     # Entrypoint for the Tkinter tier-rating UI
├── predict_params.py           # Standalone ONNX Runtime CLI for parameter suggestions
├── manifest.example.jsonl      # Example schema for manifest.jsonl
├── pyproject.toml              # Project metadata & dependencies
├── ui/                         # Modular Tkinter rating app
│   ├── app.py                  # Main rating grid, navigation, filters, and auto-save
│   ├── lightbox.py             # Full-size preview modal with JSON viewer & tier hotkeys
│   ├── manifest_store.py       # Scans sorted/*_varNN.json and atomically writes manifest.jsonl
│   ├── thumbnails.py           # EXIF-aware thumbnail loader + thread-safe LRU cache
│   └── theme.py                # Dark palette constants and shared widget helpers
└── training/                   # Training, evaluation, and ONNX export pipeline
    ├── run_pipeline.py         # CLI orchestrator (--step inspect|cache|phase1|phase2|export|all)
    ├── dataset_schema.py       # Manifest integrity checks, enum/range extraction, schema.json
    ├── image_stats.py          # 38 C#-portable low-level image stats + feature_spec.md generator
    ├── param_encoding.py       # Deterministic parameter vector encoding + hflip symmetry transform
    ├── feature_cache.py        # DINOv2-Small embedding & low-level stats caching
    ├── models.py               # ImageEncoder, ScorerNet, EnsembleScorerNet, LambdaRank loss
    ├── train_phase1.py         # Multi-seed hyperparameter sweep + 5-fold ensemble training
    ├── train_phase2.py         # Optional partial ViT unfreezing (adopted only if val improves)
    ├── export_onnx.py          # ONNX export, PyTorch/ORT parity checks, INT8 benchmark
    ├── metrics.py              # NDCG@3, Top-1 hit/failure rates, analytical random baseline
    └── analyze.py              # Parameter-to-tier correlation diagnostics
```

### Ignored Local Directories

The following data and generated directories are gitignored:
- `original/` — Original source images
- `sorted/` — Rendered variations (`<stem>_var<NN>.png` + `<stem>_var<NN>.json`)
- `manifest.jsonl` — Rated dataset manifest
- `cache/` — Cached `224x224` images, embeddings, and Hugging Face / timm model weights
- `artifacts/` — Checkpoints, ONNX models, `schema.json`, `feature_spec.md`, `parity_test.json`, and reports

---

## Data Format

Place original images in `original/` and generated Pixelsorter variations in `sorted/` following the naming pattern `<stem>_var<NN>.json` alongside the rendered image.

Each line in `manifest.jsonl` corresponds to one source image and its rated variations (see [`manifest.example.jsonl`](manifest.example.jsonl)):

```json
{
  "sourceImage": "original/example.jpg",
  "split": "train",
  "variants": [
    {
      "variationIndex": 1,
      "tier": 2,
      "params": {
        "sortBy": "Hue",
        "direction": "RowLeftToRight",
        "masks": {
          "useSubjectMask": false,
          "useCannyMask": true,
          "useLuminanceMask": true,
          "combinationMode": "Subtract",
          "canny": { "thresholdPercent": 98 },
          "luminance": { "thresholdPercent": 69, "inverted": false }
        }
      }
    }
  ]
}
```

- **Tiers**: `0` (poor/rejected) to `3` (best).
- **Splits**: `train`, `val`, or `test`.

---

## 1. Generating Training Data (`Program.cs`)

[`Program.cs`](Program.cs) is meant to be dropped into the console app project in [PixelsorterClassLib](https://github.com/h43lb1t0/PixelsorterClassLib) to generate the rendered training variations. It is kept in this repository rather than committed to `PixelsorterClassLib` because it is only needed for training data generation and not part of the library itself.

When run from the `PixelsorterClassLib` console app:
- Accepts optional CLI arguments: `<inputDir> <outputDir>` (defaulting to `original/` and `sorted/`).
- Samples `7` random Pixelsorter variations per source image using the same valid parameter and mask combinations as `PixelsorterApp`.
- Writes `<stem>_var<NN>.png` and `<stem>_var<NN>.json` to the output directory, automatically skipping images that already have all variations generated.

---

## 2. Rating UI

Launch the desktop rating app:

```bash
uv run python main.py
```

Optional CLI flags:
- `--sorted-dir PATH` (default: `sorted`)
- `--original-dir PATH` (default: `original`)
- `--manifest PATH` (default: `manifest.jsonl`)

### Key Features & Shortcuts
- Automatically resumes at the first unrated image and prefetches thumbnails for the next group.
- **Unrated filter** (`Nur unbewertete`) and jump-by-index/filename search box.
- **Split 85/15** button to randomly assign all saved manifest entries into `train` (85%) and `val` (15%).
- **Main view shortcuts**:
  - `←` / `→` (or `PageUp` / `PageDown`): Auto-save and switch image
  - `Enter`: Save (setting any unrated variants to Tier 0) and advance
  - `Ctrl+S`: Save current image
  - `R`: Set remaining unrated variants to Tier 0
  - `N`: Jump to next unrated image
  - Click any card image: Open full-size lightbox
- **Lightbox shortcuts**:
  - `←` / `→`: Previous / next image group
  - `A` / `D`: Previous / next variation
  - `0`–`3`: Assign Tier 0–3 directly
  - `Esc`: Close lightbox

---

## 3. Training & ONNX Export Pipeline

Run the full pipeline end-to-end:

```bash
uv run python -m training.run_pipeline --step all
```

Or run individual stages:

```bash
uv run python -m training.run_pipeline --step inspect
uv run python -m training.run_pipeline --step cache [--force-cache]
uv run python -m training.run_pipeline --step phase1
uv run python -m training.run_pipeline --step phase2
uv run python -m training.run_pipeline --step export
```

### Model & Training Overview
- **Image Features (`422`-dim)**:
  - `384`-dim CLS embedding from **DINOv2-Small** (`vit_small_patch14_dinov2.lvd142m`) on `224x224` bilinear-resized RGB images (with ImageNet normalization baked into `encoder.onnx`).
  - `38`-dim standardized low-level image statistics (log aspect ratio, luminance percentiles/IQR/entropy, saturation, color temperature/tint, Sobel edge strength & directional H/V ratio, and `3x3` spatial luminance/edge grids).
- **Parameter Features (`27`-dim)**: One-hot `sortBy`, one-hot `direction`, `sin`/`cos` of `arbitraryAngle`, mask flags and normalized active mask count, `combinationMode`, and normalized mask thresholds/padding/inversion flags.
- **Architecture**: Two-Tower Scorer MLP (`ScorerNet`) fusing image and parameter projections via `[img, param, img * param]`, trained as a **5-fold ensemble** (`EnsembleScorerNet`).
- **Loss & Augmentation**: LambdaRank-weighted Bradley-Terry pairwise ranking loss per image, paired with exact horizontal-flip symmetry augmentation (`RowLeftToRight <-> RowRightToLeft`, `theta -> (180 - theta) % 360`, flipped spatial grid stats).
- **Phase 2 (Optional)**: Tests cautiously unfreezing the last 2 ViT blocks; only adopted if both validation `NDCG@3` and `top1 == 0` failure rate improve over Phase 1.
- **Export & Verification**: Exports single-file `artifacts/onnx/encoder.onnx` (FP32), `artifacts/onnx/encoder_int8.onnx` (dynamic INT8 benchmark), and `artifacts/onnx/scorer.onnx` (dynamic batch `N`), verifies `< 1e-4` max absolute error against PyTorch on validation images, and writes `artifacts/schema.json`, `artifacts/feature_spec.md`, `artifacts/parity_test.json`, and `artifacts/export_report.json`.

---

## 4. Parameter Recommendation CLI (ONNX)

Predict the best Pixelsorter parameter sets for any image using the exported ONNX models:

```bash
uv run python predict_params.py path/to/image.jpg
```

Common options:

```bash
# Return top 5 diverse suggestions while excluding Lightness
uv run python predict_params.py path/to/image.jpg --exclude-sort-by Lightness --top-k 5

# Restrict search to specific sortBy modes
uv run python predict_params.py path/to/image.jpg --sort-by Hue,Saturation

# Disable sortBy diversity (raw top-k by score) with a fixed seed
uv run python predict_params.py path/to/image.jpg --candidates 2000 --top-k 5 --no-diverse --seed 42

# Machine-readable JSON output (single best parameter object when --top-k 1)
uv run python predict_params.py path/to/image.jpg --top-k 1 --json
```

The search runs in two stages:
1. **Stratified sampling** across all `(sortBy × direction)` combinations.
2. **Local numeric refinement** (Gaussian perturbations around the strongest candidates per `sortBy`), followed by diversity-aware top-k selection.

---

## C# / .NET MAUI Integration

Running the `export` step generates everything needed to port inference to C# (e.g., SkiaSharp / ImageSharp + `Microsoft.ML.OnnxRuntime`):
- `artifacts/onnx/encoder.onnx` (or `encoder_int8.onnx`) and `artifacts/onnx/scorer.onnx`
- `artifacts/schema.json` — Enum ordering, numeric ranges, train-split standardization `mean`/`std`, and verified ONNX tensor shapes
- `artifacts/feature_spec.md` — Exact formulas for image resizing, all 38 low-level stats, and parameter encoding
- `artifacts/parity_test.json` — Reference inputs, embeddings, low-level stats, encoded parameters, and ONNX scores for representative validation images
