"""C#-reproducible image loading, resizing, and low-level image statistics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None


LOW_LEVEL_STAT_NAMES: list[str] = [
    "aspect_ratio_log",
    "lum_mean",
    "lum_std",
    "lum_p10",
    "lum_p50",
    "lum_p90",
    "sat_mean",
    "sat_std",
    "sat_p90",
    "temp_rb_mean",
    "tint_g_rb_mean",
    "edge_mean",
    "edge_p90",
    "edge_frac_015",
    "edge_frac_030",
    # Directional edge & contrast/entropy features
    "edge_x_mean",
    "edge_y_mean",
    "edge_hv_ratio",
    "lum_iqr",
    "lum_entropy",
    # 3x3 spatial luminance grid (row-major r0c0..r2c2)
    "grid_lum_r0c0",
    "grid_lum_r0c1",
    "grid_lum_r0c2",
    "grid_lum_r1c0",
    "grid_lum_r1c1",
    "grid_lum_r1c2",
    "grid_lum_r2c0",
    "grid_lum_r2c1",
    "grid_lum_r2c2",
    # 3x3 spatial edge density grid (row-major r0c0..r2c2)
    "grid_edge_r0c0",
    "grid_edge_r0c1",
    "grid_edge_r0c2",
    "grid_edge_r1c0",
    "grid_edge_r1c1",
    "grid_edge_r1c2",
    "grid_edge_r2c0",
    "grid_edge_r2c1",
    "grid_edge_r2c2",
]

STANDARDIZATION_EPS: float = 1e-6

# --- Encoder input geometry (aspect-preserving, fixed patch budget) ---
# The encoder image keeps the original aspect ratio. Its size is chosen so that the number of
# 14x14 ViT patches is ~ENCODER_PATCH_BUDGET (256 == 16x16 == the compute cost of 224x224).
# A square image therefore maps to exactly 224x224. Raise the budget (e.g. 576 ~ 336x336)
# to feed DINOv2 a higher resolution at ~quadratic extra cost.
ENCODER_PATCH_SIZE: int = 14
ENCODER_PATCH_BUDGET: int = 256
ENCODER_MAX_ASPECT: float = 4.0  # aspect ratios beyond 4:1 / 1:4 are squashed to this limit
ENCODER_MIN_GRID: int = 4

# --- Low-level stats image geometry (aspect-preserving, fixed long side) ---
STATS_LONG_SIDE: int = 768


def _round_half_up(x: float) -> int:
    """Deterministic rounding (C#: (int)Math.Floor(x + 0.5))."""
    return int(math.floor(x + 0.5))


def compute_encoder_size(orig_w: int, orig_h: int) -> Tuple[int, int]:
    """Return (width, height) of the encoder input: multiples of 14, aspect-preserving, ~256 patches."""
    aspect = float(orig_w) / float(orig_h)
    aspect = min(ENCODER_MAX_ASPECT, max(1.0 / ENCODER_MAX_ASPECT, aspect))
    grid_w = max(ENCODER_MIN_GRID, _round_half_up(math.sqrt(ENCODER_PATCH_BUDGET * aspect)))
    grid_h = max(ENCODER_MIN_GRID, _round_half_up(math.sqrt(ENCODER_PATCH_BUDGET / aspect)))
    return grid_w * ENCODER_PATCH_SIZE, grid_h * ENCODER_PATCH_SIZE


def compute_stats_size(orig_w: int, orig_h: int) -> Tuple[int, int]:
    """Return (width, height) of the stats image: aspect-preserving, long side = STATS_LONG_SIDE."""
    if orig_w >= orig_h:
        w = STATS_LONG_SIDE
        h = max(3, _round_half_up(STATS_LONG_SIDE * orig_h / orig_w))
    else:
        h = STATS_LONG_SIDE
        w = max(3, _round_half_up(STATS_LONG_SIDE * orig_w / orig_h))
    return w, h


def load_and_preprocess_image(
    image_path: Path,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """
    Load image, apply EXIF orientation, convert to RGB, and produce two bilinear resizes
    (no cropping, aspect ratio preserved):

    Returns:
        enc_hwc:   float32 (H_enc, W_enc, 3) in [0, 1], sizes from compute_encoder_size()
        stats_hwc: float32 (H_st, W_st, 3) in [0, 1], sizes from compute_stats_size()
        orig_size: (width, height) after EXIF orientation
    """
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        orig_w, orig_h = im.size
        enc_im = im.resize(compute_encoder_size(orig_w, orig_h), Image.Resampling.BILINEAR)
        st_im = im.resize(compute_stats_size(orig_w, orig_h), Image.Resampling.BILINEAR)
        enc_hwc = np.asarray(enc_im, dtype=np.float32) / 255.0
        stats_hwc = np.asarray(st_im, dtype=np.float32) / 255.0
    return enc_hwc, stats_hwc, (orig_w, orig_h)


def _grid_bounds(n: int) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    b1 = _round_half_up(n / 3.0)
    b2 = _round_half_up(2.0 * n / 3.0)
    return ((0, b1), (b1, b2), (b2, n))


def compute_low_level_stats(rgb_hwc: np.ndarray, orig_size: Tuple[int, int]) -> np.ndarray:
    """
    Compute the 38 low-level image statistics with simple operations easily portable to C#.

    Args:
        rgb_hwc: float32 array of shape (H, W, 3) in [0.0, 1.0] (the stats image).
        orig_size: (width, height) of the EXIF-oriented original image.

    Returns:
        float32 array of shape (38,) matching LOW_LEVEL_STAT_NAMES.
    """
    orig_w, orig_h = orig_size
    aspect_ratio_log = float(np.clip(math.log(float(orig_w) / float(orig_h)), -2.0, 2.0))

    r = rgb_hwc[:, :, 0].astype(np.float64)
    g = rgb_hwc[:, :, 1].astype(np.float64)
    b = rgb_hwc[:, :, 2].astype(np.float64)

    # Luminance: Y = 0.299 R + 0.587 G + 0.114 B
    y = 0.299 * r + 0.587 * g + 0.114 * b
    lum_mean = float(np.mean(y))
    lum_std = float(np.std(y, ddof=0))
    lum_p10, lum_p50, lum_p90 = [
        float(v) for v in np.percentile(y, [10.0, 50.0, 90.0], method="linear")
    ]
    lum_iqr = lum_p90 - lum_p10

    # 8-bin luminance Shannon entropy normalized to [0, 1] by log2(8) = 3.0
    bin_idx = np.clip((y * 8.0).astype(np.int64), 0, 7)
    hist = np.bincount(bin_idx.ravel(), minlength=8).astype(np.float64)
    probs = hist / float(y.size)
    nz = probs[probs > 0.0]
    lum_entropy = float(-np.sum(nz * np.log2(nz)) / 3.0)

    # Saturation: S = (max - min) / (max + 1e-6)
    c_max = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    s = (c_max - c_min) / (c_max + 1e-6)
    sat_mean = float(np.mean(s))
    sat_std = float(np.std(s, ddof=0))
    sat_p90 = float(np.percentile(s, 90.0, method="linear"))

    # Color temperature / tint proxies
    temp_rb_mean = float(np.mean(r - b))
    tint_g_rb_mean = float(np.mean(g - 0.5 * (r + b)))

    # 3x3 Sobel filter on luminance Y (valid interior pixels only, (H-2) x (W-2))
    gx = (
        -1.0 * y[0:-2, 0:-2] + 1.0 * y[0:-2, 2:]
        - 2.0 * y[1:-1, 0:-2] + 2.0 * y[1:-1, 2:]
        - 1.0 * y[2:, 0:-2] + 1.0 * y[2:, 2:]
    )
    gy = (
        -1.0 * y[0:-2, 0:-2] - 2.0 * y[0:-2, 1:-1] - 1.0 * y[0:-2, 2:]
        + 1.0 * y[2:, 0:-2] + 2.0 * y[2:, 1:-1] + 1.0 * y[2:, 2:]
    )
    grad = np.sqrt(gx * gx + gy * gy) / 4.0

    edge_mean = float(np.mean(grad))
    edge_p90 = float(np.percentile(grad, 90.0, method="linear"))
    edge_frac_015 = float(np.mean(grad > 0.15))
    edge_frac_030 = float(np.mean(grad > 0.30))

    # Directional edge strength: |Gx|/4 (vertical edges) vs |Gy|/4 (horizontal edges)
    edge_x_mean = float(np.mean(np.abs(gx)) / 4.0)
    edge_y_mean = float(np.mean(np.abs(gy)) / 4.0)
    edge_hv_ratio = float((edge_x_mean - edge_y_mean) / (edge_x_mean + edge_y_mean + 1e-6))

    # 3x3 spatial luminance grid on H x W: bounds round(k*n/3)
    lum_rows = _grid_bounds(y.shape[0])
    lum_cols = _grid_bounds(y.shape[1])
    grid_lum = [
        float(np.mean(y[r0:r1, c0:c1]))
        for r0, r1 in lum_rows
        for c0, c1 in lum_cols
    ]

    # 3x3 spatial edge grid on the (H-2) x (W-2) Sobel interior
    edge_rows = _grid_bounds(grad.shape[0])
    edge_cols = _grid_bounds(grad.shape[1])
    grid_edge = [
        float(np.mean(grad[r0:r1, c0:c1]))
        for r0, r1 in edge_rows
        for c0, c1 in edge_cols
    ]

    return np.array(
        [
            aspect_ratio_log,
            lum_mean,
            lum_std,
            lum_p10,
            lum_p50,
            lum_p90,
            sat_mean,
            sat_std,
            sat_p90,
            temp_rb_mean,
            tint_g_rb_mean,
            edge_mean,
            edge_p90,
            edge_frac_015,
            edge_frac_030,
            edge_x_mean,
            edge_y_mean,
            edge_hv_ratio,
            lum_iqr,
            lum_entropy,
            *grid_lum,
            *grid_edge,
        ],
        dtype=np.float32,
    )


def standardize_stats(
    raw_stats: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    eps: float = STANDARDIZATION_EPS,
) -> np.ndarray:
    """Standardize raw stats using train-split mean and std."""
    return ((raw_stats - mean) / (std + eps)).astype(np.float32)


def write_feature_spec_md(spec_path: Path) -> None:
    """Generate artifacts/feature_spec.md for 1:1 C# (.NET MAUI) porting."""
    content = """# Feature Specification (C# / .NET MAUI Parity Guide)

This document defines the exact image preprocessing, low-level image statistics, and parameter
feature encoding used during training and ONNX export. Implement every step identically in C#
(e.g., SkiaSharp / ImageSharp) and verify against `artifacts/parity_test.json`.

---

## 1. Image Loading & Resizing

1. **Decode & EXIF Orientation:** Decode the input image and apply EXIF orientation (`exif_transpose`) **before** measuring original dimensions.
2. **Original Dimensions:** Record `(origWidth, origHeight)` of the EXIF-oriented image.
3. **Color Space:** Convert to 3-channel sRGB (`R, G, B`).
4. **Two bilinear resizes (`PIL.Image.Resampling.BILINEAR`), both aspect-preserving, no cropping, no padding.**
   Define `roundHalfUp(x) = floor(x + 0.5)`.
   * **Encoder image** (fixed ViT patch budget `P = 256`, patch size `14`, aspect clip `4.0`):
     ```text
     a      = clamp(origWidth / origHeight, 1/4, 4)
     gridW  = max(4, roundHalfUp(sqrt(P * a)))
     gridH  = max(4, roundHalfUp(sqrt(P / a)))
     encW   = 14 * gridW,  encH = 14 * gridH        (square image -> 224 x 224)
     ```
   * **Stats image** (long side `768`):
     ```text
     if origWidth >= origHeight: stW = 768, stH = max(3, roundHalfUp(768 * origHeight / origWidth))
     else:                       stH = 768, stW = max(3, roundHalfUp(768 * origWidth / origHeight))
     ```
5. **Normalization for `encoder.onnx`:** Convert each 8-bit channel `c in [0..255]` of the **encoder image** to `float32` via `c / 255.0f` in `[0.0, 1.0]`, arranged in `NCHW` layout `[1, 3, encH, encW]` (`channel 0 = R`, `channel 1 = G`, `channel 2 = B`). The ONNX input has dynamic `H`/`W` (multiples of 14).
   - **Important:** ImageNet channel normalization (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`) is baked **inside** `encoder.onnx`. Do **not** apply ImageNet normalization in C#.
6. **Embedding (`768`-dim):** `encoder.onnx` outputs `[CLS token (384) | mean of all patch tokens (384)]` after the final LayerNorm of DINOv2-Small.

---

## 2. Low-Level Image Statistics (38 Features)

Compute all pixel statistics in `double` (or `float64`) precision on the **stats image** (`H x W`, `M = H * W` pixels)
with `R, G, B in [0.0, 1.0]`, then cast the resulting 38-element vector to `float32`.
The Sobel interior has `(H-2) x (W-2)` pixels.

### Helper Definitions

* **Population Standard Deviation (`ddof = 0`):**
  $$\\sigma(X) = \\sqrt{\\frac{1}{M} \\sum_{k=0}^{M-1} (x_k - \\mu)^2}$$
* **Linear-Interpolated Percentile (`p` in `[0, 100]`):**
  Sort the `M` values ascending into `a[0 .. M-1]`. Compute real index `idx = (p / 100.0) * (M - 1)`.
  Let `lo = floor(idx)`, `hi = ceil(idx)`, `frac = idx - lo`.
  $$\\text{percentile}(a, p) = a[lo] + frac \\cdot (a[hi] - a[lo])$$
  (Matches `numpy.percentile(..., method="linear")`.)

### Feature Order (Indices `0..37`)

| Index | Name | Exact Formula |
| ---: | --- | --- |
| 0 | `aspect_ratio_log` | $\\text{clip}(\\ln(\\text{origWidth} / \\text{origHeight}), -2.0, 2.0)$ |
| 1 | `lum_mean` | Mean of $Y = 0.299 R + 0.587 G + 0.114 B$ over all $M$ pixels of the stats image |
| 2 | `lum_std` | Population std (`ddof=0`) of $Y$ |
| 3 | `lum_p10` | 10th percentile of $Y$ (linear interpolation) |
| 4 | `lum_p50` | 50th percentile of $Y$ (linear interpolation) |
| 5 | `lum_p90` | 90th percentile of $Y$ (linear interpolation) |
| 6 | `sat_mean` | Mean of $S = \\frac{\\max(R,G,B) - \\min(R,G,B)}{\\max(R,G,B) + 10^{-6}}$ over all $M$ pixels |
| 7 | `sat_std` | Population std (`ddof=0`) of $S$ |
| 8 | `sat_p90` | 90th percentile of $S$ (linear interpolation) |
| 9 | `temp_rb_mean` | Mean of $(R - B)$ over all $M$ pixels |
| 10 | `tint_g_rb_mean` | Mean of $(G - 0.5 \\cdot (R + B))$ over all $M$ pixels |
| 11 | `edge_mean` | Mean of Sobel gradient magnitude $G$ over the $(H-2) \\times (W-2)$ interior pixels |
| 12 | `edge_p90` | 90th percentile of $G$ over the interior pixels |
| 13 | `edge_frac_015` | Fraction of interior pixels with $G > 0.15$ (strictly greater) |
| 14 | `edge_frac_030` | Fraction of interior pixels with $G > 0.30$ (strictly greater) |
| 15 | `edge_x_mean` | Mean of $|G_x| / 4.0$ over the interior pixels (vertical edge strength) |
| 16 | `edge_y_mean` | Mean of $|G_y| / 4.0$ over the interior pixels (horizontal edge strength) |
| 17 | `edge_hv_ratio` | $(\\text{edge\\_x\\_mean} - \\text{edge\\_y\\_mean}) / (\\text{edge\\_x\\_mean} + \\text{edge\\_y\\_mean} + 10^{-6})$ |
| 18 | `lum_iqr` | $\\text{lum\\_p90} - \\text{lum\\_p10}$ |
| 19 | `lum_entropy` | Normalized 8-bin Shannon entropy of $Y$: bin $= \\text{clip}(\\lfloor 8 Y \\rfloor, 0, 7)$, $-\\sum_{p_b>0} p_b \\log_2(p_b) / 3.0$ |
| 20..28 | `grid_lum_r{0..2}c{0..2}` | Row-major 3x3 spatial mean of $Y$; for an axis of length `n` the slices are `[0:b1]`, `[b1:b2]`, `[b2:n]` with `b1 = roundHalfUp(n/3)`, `b2 = roundHalfUp(2n/3)` |
| 29..37 | `grid_edge_r{0..2}c{0..2}` | Row-major 3x3 spatial mean of $G$ on the $(H-2) \\times (W-2)$ interior, same slicing rule with `n = H-2` / `W-2` |

### 3x3 Sobel Filter Definition (Valid Interior)

For every interior pixel `(y, x)` with `y in [1..H-2]` and `x in [1..W-2]`:

```text
Gx(y, x) = -1 * Y[y-1, x-1] + 1 * Y[y-1, x+1]
           -2 * Y[y,   x-1] + 2 * Y[y,   x+1]
           -1 * Y[y+1, x-1] + 1 * Y[y+1, x+1]

Gy(y, x) = -1 * Y[y-1, x-1] - 2 * Y[y-1, x] - 1 * Y[y-1, x+1]
           +1 * Y[y+1, x-1] + 2 * Y[y+1, x] + 1 * Y[y+1, x+1]

G(y, x)  = sqrt(Gx * Gx + Gy * Gy) / 4.0
```

### Standardization (Using `artifacts/schema.json`)

Load `low_level_stats.train_mean`, `low_level_stats.train_std`, and `low_level_stats.standardization_eps` (`1e-6`) from `artifacts/schema.json`. For each feature `k in [0..37]`:

```text
stat_std[k] = (stat_raw[k] - train_mean[k]) / (train_std[k] + 1e-6)
```

Concatenate the `768`-dim embedding from `encoder.onnx` (DINOv2-Small `vit_small_patch14_dinov2.lvd142m`, CLS + mean patch token) with the `38`-dim `stat_std` vector to form the `806`-dim `image_features` vector:

```text
image_features[0..767]   = embedding[0..767]
image_features[768..805] = stat_std[0..37]
```

---

## 3. Parameter Encoding (`params` -> `param_features`)

Use the exact enum order stored in `artifacts/schema.json` (`enums.sortBy`, `enums.direction`, `enums.combinationMode`). Missing optional blocks/fields must be encoded as `0.0f`:

1. `sortBy`: One-hot vector in alphabetical order (`schema.enums.sortBy`).
2. `direction`: One-hot vector in alphabetical order (`schema.enums.direction`).
3. `arbitraryAngle_sin`, `arbitraryAngle_cos`:
   - If `direction == "ArbitraryAngle"`: `sin(angleDeg * PI / 180.0)`, `cos(angleDeg * PI / 180.0)`.
   - Otherwise: `0.0f, 0.0f`.
4. Mask flags & count:
   - `useSubjectMask`: `1.0f` if true else `0.0f`
   - `useCannyMask`: `1.0f` if true else `0.0f`
   - `useLuminanceMask`: `1.0f` if true else `0.0f`
   - `activeMaskCount_norm`: `(useSubjectMask + useCannyMask + useLuminanceMask) / 3.0f`
5. `combinationMode`: One-hot vector in alphabetical order (`schema.enums.combinationMode`). If absent (`activeMaskCount < 2`), all columns are `0.0f`.
6. Mask parameters:
   - `subject.detectionSensitivity_norm`: `detectionSensitivity / 100.0f` if `useSubjectMask` else `0.0f`
   - `subject.padding_norm`: `padding / 100.0f` if `useSubjectMask` else `0.0f`
   - `subject.inverted`: `1.0f` if `useSubjectMask && subject.inverted` else `0.0f`
   - `canny.thresholdPercent_norm`: `thresholdPercent / 100.0f` if `useCannyMask` else `0.0f`
   - `luminance.thresholdPercent_norm`: `thresholdPercent / 100.0f` if `useLuminanceMask` else `0.0f`
   - `luminance.inverted`: `1.0f` if `useLuminanceMask && luminance.inverted` else `0.0f`

---

## 4. Inference Workflow in .NET MAUI

1. Preprocess photo once (encoder image `[1, 3, encH, encW]` float32 RGB `[0,1]` + stats image), run `encoder.onnx` once -> `embedding [1, 768]`.
2. Compute & standardize the 38 low-level stats on the stats image -> concatenate to `imgFeat [806]`.
3. Generate `N` candidate parameter sets (e.g., `N = 100`), encode into `param_features [N, N_params]`.
4. Tile `imgFeat` to `image_features [N, 806]`.
5. Run `scorer.onnx` once -> `score [N, 1]`. Sort candidates descending by `score` and return the top suggestions.
"""
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(content, encoding="utf-8")
