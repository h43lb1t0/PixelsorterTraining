"""End-to-end training, evaluation, ONNX export, and verification pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .analyze import analyze_parameter_correlations
from .dataset_schema import build_param_feature_names, inspect_dataset, load_manifest, save_schema
from .export_onnx import (
    benchmark_quantized_encoder,
    export_models_to_onnx,
    generate_parity_test_json,
    verify_onnx_parity,
)
from .feature_cache import CACHE_VERSION, ENCODER_INPUTS_FILENAME, build_feature_cache, load_feature_cache
from .image_stats import LOW_LEVEL_STAT_NAMES, write_feature_spec_md
from .models import DINOV2_EMBEDDING_DIM, EnsembleScorerNet, ImageEncoder, ScorerConfig, ScorerNet
from .train_phase1 import run_phase1_tuning
from .train_phase2 import run_phase2_finetuning


def run_step_inspect(project_root: Path) -> dict[str, Any]:
    manifest_path = project_root / "manifest.jsonl"
    artifacts_dir = project_root / "artifacts"
    summary = inspect_dataset(project_root, manifest_path)

    print("=== Dataset Inspection Summary ===")
    print(f"Total images: {summary['total_images']} | Total variants: {summary['total_variants']}")
    print(f"Splits: {summary['split_counts']}")
    print(f"Variant count dist: {summary['variant_count_distribution']}")
    print(f"Tier dist overall: {summary['tier_distribution_overall']}")
    print(f"Tier dist by split: {summary['tier_distribution_by_split']}")
    print(
        f"No tier diff overall: {summary['no_tier_diff_overall']} "
        f"by split: {summary['no_tier_diff_by_split']}"
    )
    print(f"All tier==0 by split: {summary['all_zero_tier_by_split']}")
    print(
        f"Integrity: missing={summary['missing_images_count']}, "
        f"unreadable={summary['unreadable_images_count']}, "
        f"duplicates={summary['duplicate_sources_count']}, "
        f"leakage={summary['leakage_sources_count']}"
    )
    print(f"Unexpected param keys: {summary['unexpected_param_keys']}")
    print(f"Unexpected mask keys: {summary['unexpected_mask_keys']}")
    print(f"Enums: {json.dumps(summary['enums'], ensure_ascii=False)}")
    print(f"Numeric ranges: {json.dumps(summary['numeric_ranges'], ensure_ascii=False)}")

    if summary["missing_images_count"] > 0:
        raise RuntimeError(f"Missing images found: {summary['missing_images_sample']}")
    if summary["unreadable_images_count"] > 0:
        raise RuntimeError(f"Unreadable images found: {summary['unreadable_images_sample']}")
    if summary["leakage_sources_count"] > 0:
        raise RuntimeError("Data leakage detected: sourceImage appears in multiple splits!")
    if summary["duplicate_sources_count"] > 0:
        raise RuntimeError("Duplicate sourceImage entries detected in manifest!")

    save_schema(artifacts_dir / "schema.json", summary, LOW_LEVEL_STAT_NAMES)
    write_feature_spec_md(artifacts_dir / "feature_spec.md")
    (artifacts_dir / "inspection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def run_step_cache(project_root: Path, force: bool = False) -> dict[str, Any]:
    manifest_path = project_root / "manifest.jsonl"
    artifacts_dir = project_root / "artifacts"
    cache_path = project_root / "cache" / "image_features.npz"
    summary = json.loads((artifacts_dir / "inspection_summary.json").read_text(encoding="utf-8"))
    records = load_manifest(manifest_path)

    need_rebuild = force or (not cache_path.exists())
    if not need_rebuild:
        cache = load_feature_cache(cache_path)
        encoder_inputs_path = cache_path.parent / ENCODER_INPUTS_FILENAME
        if (
            cache.get("cache_version", 1) != CACHE_VERSION
            or not encoder_inputs_path.exists()
            or cache["raw_stats"].shape[1] != len(LOW_LEVEL_STAT_NAMES)
            or "hflip_embeddings" not in cache
            or cache["embeddings"].shape[1] != DINOV2_EMBEDDING_DIM
        ):
            print("[Cache] Existing cache is outdated (preprocessing/backbone/stats changed); rebuilding...")
            need_rebuild = True
        else:
            print(f"[Cache] Loading existing feature cache from {cache_path}")

    if need_rebuild:
        print(
            f"[Cache] Building DINOv2-Small embeddings (CLS + mean patch) + {len(LOW_LEVEL_STAT_NAMES)} low-level stats "
            f"+ hflip train augmentation for {len(records)} images..."
        )
        cache = build_feature_cache(
            project_root=project_root,
            records=records,
            enums=summary["enums"],
            cache_path=cache_path,
        )
        print(f"[Cache] Saved to {cache_path} ({cache_path.stat().st_size / (1024 * 1024):.2f} MB)")

    write_feature_spec_md(artifacts_dir / "feature_spec.md")
    save_schema(
        artifacts_dir / "schema.json",
        summary,
        LOW_LEVEL_STAT_NAMES,
        stat_mean=[float(x) for x in cache["stat_mean"]],
        stat_std=[float(x) for x in cache["stat_std"]],
        embedding_dim=int(cache["embeddings"].shape[1]),
    )
    return cache


def run_step_phase1(project_root: Path) -> dict[str, Any]:
    artifacts_dir = project_root / "artifacts"
    cache = load_feature_cache(project_root / "cache" / "image_features.npz")
    ckpt_path = artifacts_dir / "checkpoints" / "phase1_best.pt"
    res = run_phase1_tuning(cache, ckpt_path)
    (artifacts_dir / "phase1_results.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Phase 1] Best config: {res['best_name']} (epoch {res['best_epoch']})")
    print(f"[Phase 1] Val metrics: {json.dumps(res['val_metrics'], indent=2)}")
    print(f"[Phase 1] Val random baseline: {json.dumps(res['baselines']['val'], indent=2)}")
    return res


def run_step_phase2(project_root: Path) -> dict[str, Any]:
    artifacts_dir = project_root / "artifacts"
    cache = load_feature_cache(project_root / "cache" / "image_features.npz")
    p1_ckpt = artifacts_dir / "checkpoints" / "phase1_best.pt"
    p2_ckpt = artifacts_dir / "checkpoints" / "phase2_best.pt"
    res = run_phase2_finetuning(
        project_root=project_root,
        cache=cache,
        phase1_ckpt_path=p1_ckpt,
        phase2_ckpt_path=p2_ckpt,
        num_unfrozen_blocks=2,
        backbone_lr=1e-5,
        scorer_lr=1e-4,
        weight_decay=1e-2,
        batch_size=24,
        max_epochs=18,
        patience=6,
    )
    (artifacts_dir / "phase2_results.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[Phase 2] Adopted={res['adopted']} | "
        f"val_ndcg: {res['phase1_val_ndcg@3']:.4f} -> {res['phase2_val_ndcg@3']:.4f} | "
        f"val_top1_eq0: {res['phase1_val_top1_eq0']:.4f} -> {res['phase2_val_top1_eq0']:.4f}"
    )
    return res


def run_step_export(project_root: Path) -> dict[str, Any]:
    artifacts_dir = project_root / "artifacts"
    onnx_dir = artifacts_dir / "onnx"
    summary = json.loads((artifacts_dir / "inspection_summary.json").read_text(encoding="utf-8"))
    records = load_manifest(project_root / "manifest.jsonl")
    cache = load_feature_cache(project_root / "cache" / "image_features.npz")

    p1_ckpt = torch.load(
        artifacts_dir / "checkpoints" / "phase1_best.pt", map_location="cpu", weights_only=False
    )
    p2_path = artifacts_dir / "checkpoints" / "phase2_best.pt"
    p2_ckpt = (
        torch.load(p2_path, map_location="cpu", weights_only=False) if p2_path.exists() else None
    )

    use_phase2 = bool(p2_ckpt is not None and p2_ckpt.get("adopted", False))
    encoder = ImageEncoder(pretrained=True)
    active_ckpt = p2_ckpt if use_phase2 else p1_ckpt
    assert active_ckpt is not None
    scorer_cfg = ScorerConfig(**active_ckpt["scorer_config"])
    is_ensemble = bool(active_ckpt.get("is_ensemble", False))
    n_folds = int(active_ckpt.get("n_folds", 1))
    if is_ensemble:
        scorer: torch.nn.Module = EnsembleScorerNet([scorer_cfg for _ in range(n_folds)])
    else:
        scorer = ScorerNet(scorer_cfg)
    scorer.load_state_dict(active_ckpt["scorer_state_dict"])

    if use_phase2:
        print(f"[Export] Using Phase 2 fine-tuned encoder + scorer (ensemble={is_ensemble}, k={n_folds}).")
        encoder.load_state_dict(active_ckpt["encoder_state_dict"])
        selected_phase = 2
    else:
        print(f"[Export] Using Phase 1 frozen DINOv2-Small encoder + scorer (ensemble={is_ensemble}, k={n_folds}).")
        selected_phase = 1

    img_feat_dim = cache["embeddings"].shape[1] + cache["std_stats"].shape[1]
    param_feat_dim = cache["param_features"].shape[2]

    export_info = export_models_to_onnx(
        encoder=encoder,
        scorer=scorer,
        onnx_dir=onnx_dir,
        img_feat_dim=img_feat_dim,
        param_feat_dim=param_feat_dim,
        opset_version=18,
    )

    encoder_path = Path(export_info["encoder"]["path"])
    scorer_path = Path(export_info["scorer"]["path"])

    parity_info = verify_onnx_parity(
        project_root=project_root,
        records=records,
        cache=cache,
        encoder=encoder,
        scorer=scorer,
        encoder_path=encoder_path,
        scorer_path=scorer_path,
        num_val_images=32,
    )

    generate_parity_test_json(
        project_root=project_root,
        records=records,
        cache=cache,
        enums=summary["enums"],
        encoder_path=encoder_path,
        scorer_path=scorer_path,
        output_path=artifacts_dir / "parity_test.json",
        num_examples=3,
    )

    quant_info = benchmark_quantized_encoder(
        project_root=project_root,
        records=records,
        cache=cache,
        encoder_fp32_path=encoder_path,
        scorer_path=scorer_path,
        onnx_dir=onnx_dir,
    )

    # Update schema.json with final verified ONNX contract
    onnx_contract = {
        "selected_phase": selected_phase,
        "encoder": {
            "filename": "encoder.onnx",
            "opset": export_info["encoder"]["opset"],
            "inputs": export_info["encoder"]["inputs"],
            "outputs": export_info["encoder"]["outputs"],
        },
        "scorer": {
            "filename": "scorer.onnx",
            "opset": export_info["scorer"]["opset"],
            "inputs": export_info["scorer"]["inputs"],
            "outputs": export_info["scorer"]["outputs"],
            "note": f"Repeat [{img_feat_dim}] image_features across N candidate parameter rows -> [N, {img_feat_dim}].",
        },
    }
    save_schema(
        artifacts_dir / "schema.json",
        summary,
        LOW_LEVEL_STAT_NAMES,
        stat_mean=[float(x) for x in cache["stat_mean"]],
        stat_std=[float(x) for x in cache["stat_std"]],
        embedding_dim=int(cache["embeddings"].shape[1]),
        onnx_contract=onnx_contract,
    )

    # Parameter correlation analysis
    param_names = build_param_feature_names(summary["enums"])
    corr_info = analyze_parameter_correlations(
        cache["param_features"],
        cache["tiers"],
        cache["splits"],
        param_names,
        variant_mask=cache["variant_mask"],
    )

    report = {
        "selected_phase": selected_phase,
        "export": export_info,
        "parity": parity_info,
        "quantization": quant_info,
        "correlations": corr_info,
    }
    (artifacts_dir / "export_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Export] Parity passed: {parity_info['passed']} "
          f"(enc max diff={parity_info['encoder_max_abs_diff']:.2e}, "
          f"scr max diff={parity_info['scorer_max_abs_diff']:.2e})")
    print(f"[Export] encoder.onnx: {export_info['encoder']['size_mb']:.2f} MB | "
          f"scorer.onnx: {export_info['scorer']['size_mb']:.2f} MB | "
          f"encoder_int8.onnx: {quant_info['int8_dynamic']['size_mb']:.2f} MB "
          f"(NDCG@3 delta={quant_info['int8_dynamic']['ndcg@3_delta']:+.4f})")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Pixelsorter ranking model training pipeline")
    parser.add_argument(
        "--step",
        choices=["all", "inspect", "cache", "phase1", "phase2", "export"],
        default="all",
    )
    parser.add_argument("--force-cache", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    if args.step in ("all", "inspect"):
        run_step_inspect(project_root)
    if args.step in ("all", "cache"):
        run_step_cache(project_root, force=args.force_cache)
    if args.step in ("all", "phase1"):
        run_step_phase1(project_root)
    if args.step in ("all", "phase2"):
        run_step_phase2(project_root)
    if args.step in ("all", "export"):
        run_step_export(project_root)


if __name__ == "__main__":
    main()
