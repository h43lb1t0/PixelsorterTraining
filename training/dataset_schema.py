"""Dataset inspection, integrity checks, and schema extraction."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from PIL import Image

from .image_stats import (
    ENCODER_MAX_ASPECT,
    ENCODER_MIN_GRID,
    ENCODER_PATCH_BUDGET,
    ENCODER_PATCH_SIZE,
    STATS_LONG_SIDE,
)
from .models import DINOV2_EMBEDDING_DIM, DINOV2_MODEL_NAME


@dataclass
class ManifestRecord:
    source_image: str
    split: str
    variants: list[dict[str, Any]]


def load_manifest(manifest_path: Path) -> list[ManifestRecord]:
    """Load all JSONL entries from manifest.jsonl."""
    records: list[ManifestRecord] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "sourceImage" not in obj or "split" not in obj or "variants" not in obj:
                raise ValueError(f"Malformed manifest record at line {line_no}")
            records.append(
                ManifestRecord(
                    source_image=str(obj["sourceImage"]),
                    split=str(obj["split"]),
                    variants=list(obj["variants"]),
                )
            )
    return records


def inspect_dataset(project_root: Path, manifest_path: Path) -> dict[str, Any]:
    """Run full integrity checks and extract enums, ranges, and summary statistics."""
    records = load_manifest(manifest_path)

    split_counts: Counter[str] = Counter()
    source_splits: dict[str, set[str]] = {}
    duplicate_sources: list[str] = []
    seen_sources: set[str] = set()

    missing_images: list[str] = []
    unreadable_images: list[str] = []
    variant_count_dist: Counter[int] = Counter()
    tier_dist_overall: Counter[int] = Counter()
    tier_dist_by_split: dict[str, Counter[int]] = {}
    no_tier_diff_overall = 0
    no_tier_diff_by_split: Counter[str] = Counter()
    all_zero_tier_by_split: Counter[str] = Counter()

    sort_by_values: set[str] = set()
    direction_values: set[str] = set()
    combination_mode_values: set[str] = set()
    unexpected_param_keys: set[str] = set()
    unexpected_mask_keys: set[str] = set()

    known_param_keys = {"sortBy", "direction", "arbitraryAngle", "masks"}
    known_mask_keys = {
        "useSubjectMask",
        "useCannyMask",
        "useLuminanceMask",
        "combinationMode",
        "subject",
        "canny",
        "luminance",
    }

    numeric_ranges: dict[str, dict[str, float | int]] = {
        "arbitraryAngle": {"min": float("inf"), "max": float("-inf"), "count": 0},
        "subject.detectionSensitivity": {"min": float("inf"), "max": float("-inf"), "count": 0},
        "subject.padding": {"min": float("inf"), "max": float("-inf"), "count": 0},
        "canny.thresholdPercent": {"min": float("inf"), "max": float("-inf"), "count": 0},
        "luminance.thresholdPercent": {"min": float("inf"), "max": float("-inf"), "count": 0},
    }

    def update_range(key: str, val: Any) -> None:
        if val is None:
            return
        fval = float(val)
        entry = numeric_ranges[key]
        if fval < entry["min"]:
            entry["min"] = fval
        if fval > entry["max"]:
            entry["max"] = fval
        entry["count"] = int(entry["count"]) + 1

    def _check_image(src: str) -> tuple[str, str | None]:
        img_path = project_root / src
        if not img_path.exists():
            return ("missing", src)
        try:
            with Image.open(img_path) as im:
                im.verify()
            return ("ok", None)
        except Exception as exc:
            return ("unreadable", f"{src}: {exc}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        for status, msg in pool.map(_check_image, [r.source_image for r in records]):
            if status == "missing" and msg is not None:
                missing_images.append(msg)
            elif status == "unreadable" and msg is not None:
                unreadable_images.append(msg)

    for rec in records:
        src = rec.source_image
        split = rec.split
        split_counts[split] += 1
        source_splits.setdefault(src, set()).add(split)
        if src in seen_sources:
            duplicate_sources.append(src)
        seen_sources.add(src)

        variants = rec.variants
        variant_count_dist[len(variants)] += 1
        tiers = [int(v["tier"]) for v in variants]
        split_tier_counter = tier_dist_by_split.setdefault(split, Counter())
        for t in tiers:
            if t not in (0, 1, 2, 3):
                raise ValueError(f"Invalid tier {t} in {src}")
            tier_dist_overall[t] += 1
            split_tier_counter[t] += 1

        if len(set(tiers)) <= 1:
            no_tier_diff_overall += 1
            no_tier_diff_by_split[split] += 1
        if all(t == 0 for t in tiers):
            all_zero_tier_by_split[split] += 1

        for var in variants:
            params = var["params"]
            unexpected_param_keys.update(set(params.keys()) - known_param_keys)
            sort_by_values.add(str(params["sortBy"]))
            direction_values.add(str(params["direction"]))
            if "arbitraryAngle" in params and params["arbitraryAngle"] is not None:
                update_range("arbitraryAngle", params["arbitraryAngle"])

            masks = params.get("masks") or {}
            unexpected_mask_keys.update(set(masks.keys()) - known_mask_keys)
            combo = masks.get("combinationMode")
            if combo is not None:
                combination_mode_values.add(str(combo))

            if "subject" in masks and masks["subject"] is not None:
                subj = masks["subject"]
                update_range("subject.detectionSensitivity", subj.get("detectionSensitivity"))
                update_range("subject.padding", subj.get("padding"))
            if "canny" in masks and masks["canny"] is not None:
                update_range("canny.thresholdPercent", masks["canny"].get("thresholdPercent"))
            if "luminance" in masks and masks["luminance"] is not None:
                update_range("luminance.thresholdPercent", masks["luminance"].get("thresholdPercent"))

    leakage_sources = [src for src, splits in source_splits.items() if len(splits) > 1]

    # Clean up infs if any count == 0
    for key, entry in numeric_ranges.items():
        if entry["count"] == 0:
            entry["min"] = 0.0
            entry["max"] = 0.0

    summary = {
        "total_images": len(records),
        "total_variants": sum(len(r.variants) for r in records),
        "split_counts": dict(sorted(split_counts.items())),
        "variant_count_distribution": {str(k): v for k, v in sorted(variant_count_dist.items())},
        "tier_distribution_overall": {str(k): tier_dist_overall[k] for k in range(4)},
        "tier_distribution_by_split": {
            sp: {str(k): cnt[k] for k in range(4)}
            for sp, cnt in sorted(tier_dist_by_split.items())
        },
        "no_tier_diff_overall": no_tier_diff_overall,
        "no_tier_diff_by_split": dict(sorted(no_tier_diff_by_split.items())),
        "all_zero_tier_by_split": dict(sorted(all_zero_tier_by_split.items())),
        "duplicate_sources_count": len(duplicate_sources),
        "leakage_sources_count": len(leakage_sources),
        "missing_images_count": len(missing_images),
        "unreadable_images_count": len(unreadable_images),
        "missing_images_sample": missing_images[:10],
        "unreadable_images_sample": unreadable_images[:10],
        "unexpected_param_keys": sorted(unexpected_param_keys),
        "unexpected_mask_keys": sorted(unexpected_mask_keys),
        "enums": {
            "sortBy": sorted(sort_by_values),
            "direction": sorted(direction_values),
            "combinationMode": sorted(combination_mode_values),
        },
        "numeric_ranges": numeric_ranges,
    }
    return summary


def build_param_feature_names(enums: dict[str, list[str]]) -> list[str]:
    """Return the exact ordered list of parameter feature names matching ParamEncoder."""
    names: list[str] = []
    for val in enums["sortBy"]:
        names.append(f"sortBy:{val}")
    for val in enums["direction"]:
        names.append(f"direction:{val}")
    names.extend(["arbitraryAngle_sin", "arbitraryAngle_cos"])
    names.extend([
        "useSubjectMask",
        "useCannyMask",
        "useLuminanceMask",
        "activeMaskCount_norm",
    ])
    for val in enums["combinationMode"]:
        names.append(f"combinationMode:{val}")
    names.extend([
        "subject.detectionSensitivity_norm",
        "subject.padding_norm",
        "subject.inverted",
        "canny.thresholdPercent_norm",
        "luminance.thresholdPercent_norm",
        "luminance.inverted",
    ])
    return names


def save_schema(
    schema_path: Path,
    inspection_summary: dict[str, Any],
    stat_names: list[str],
    stat_mean: list[float] | None = None,
    stat_std: list[float] | None = None,
    embedding_dim: int = DINOV2_EMBEDDING_DIM,
    backbone_name: str = DINOV2_MODEL_NAME,
    onnx_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and write artifacts/schema.json."""
    enums = inspection_summary["enums"]
    param_feature_names = build_param_feature_names(enums)

    schema: dict[str, Any] = {
        "schema_version": "2.0",
        "backbone": backbone_name,
        "embedding_pooling": "cls_and_mean_patch",
        "image_preprocessing": {
            "exif_transpose": True,
            "color_space": "RGB",
            "encoder_resize_mode": "aspect_preserving_patch_budget_bilinear",
            "encoder_patch_size": ENCODER_PATCH_SIZE,
            "encoder_patch_budget": ENCODER_PATCH_BUDGET,
            "encoder_max_aspect": ENCODER_MAX_ASPECT,
            "encoder_min_grid": ENCODER_MIN_GRID,
            "stats_resize_mode": "aspect_preserving_long_side_bilinear",
            "stats_long_side": STATS_LONG_SIDE,
            "pixel_range": [0.0, 1.0],
            "tensor_layout": "NCHW",
            "imagenet_normalization_inside_encoder": True,
            "imagenet_mean": [0.485, 0.456, 0.406],
            "imagenet_std": [0.229, 0.224, 0.225],
        },
        "embedding_dim": embedding_dim,
        "enums": enums,
        "numeric_ranges": inspection_summary["numeric_ranges"],
        "low_level_stats": {
            "count": len(stat_names),
            "feature_names": stat_names,
            "standardization_eps": 1e-6,
            "train_mean": stat_mean,
            "train_std": stat_std,
        },
        "param_features": {
            "count": len(param_feature_names),
            "feature_names": param_feature_names,
        },
        "image_features_concat_order": [
            f"embedding[0:{embedding_dim}]",
            f"standardized_low_level_stats[0:{len(stat_names)}]",
        ],
        "image_features_dim": embedding_dim + len(stat_names),
        "dataset_summary": {
            "total_images": inspection_summary["total_images"],
            "total_variants": inspection_summary["total_variants"],
            "split_counts": inspection_summary["split_counts"],
            "tier_distribution_overall": inspection_summary["tier_distribution_overall"],
            "tier_distribution_by_split": inspection_summary["tier_distribution_by_split"],
            "no_tier_diff_overall": inspection_summary["no_tier_diff_overall"],
            "no_tier_diff_by_split": inspection_summary["no_tier_diff_by_split"],
        },
    }
    if onnx_contract is not None:
        schema["onnx_contract"] = onnx_contract

    schema_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return schema
