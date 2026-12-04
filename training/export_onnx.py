"""ONNX export, verification, C# parity test generation, and encoder quantization benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto
import onnxruntime as ort
import torch

from .dataset_schema import ManifestRecord
from .feature_cache import ENCODER_INPUTS_FILENAME, load_encoder_inputs
from .image_stats import (
    ENCODER_MIN_GRID,
    ENCODER_PATCH_SIZE,
    LOW_LEVEL_STAT_NAMES,
    STANDARDIZATION_EPS,
    compute_low_level_stats,
    load_and_preprocess_image,
    standardize_stats,
)
from .metrics import evaluate_predictions
from .models import ImageEncoder
from .param_encoding import ParamEncoder


def _ensure_single_file_onnx(onnx_path: Path) -> None:
    """Ensure ONNX model has all weights embedded internally (no external .data sidecar)."""
    data_file = Path(str(onnx_path) + ".data")
    if data_file.exists():
        model = onnx.load(str(onnx_path), load_external_data=True)
        onnx.save_model(model, str(onnx_path), save_as_external_data=False)
        data_file.unlink()


def export_models_to_onnx(
    encoder: ImageEncoder,
    scorer: torch.nn.Module,
    onnx_dir: Path,
    img_feat_dim: int,
    param_feat_dim: int,
    opset_version: int = 18,
) -> dict[str, Any]:
    """Export encoder.onnx and scorer.onnx in CPU eval mode and validate with onnx.checker."""
    onnx_dir.mkdir(parents=True, exist_ok=True)
    encoder_path = onnx_dir / "encoder.onnx"
    scorer_path = onnx_dir / "scorer.onnx"

    encoder_cpu = encoder.to("cpu").eval()
    scorer_cpu = scorer.to("cpu").eval()

    # Non-square dummy input prevents torch.export from specializing H == W
    dummy_image = torch.rand(1, 3, 182, 280, dtype=torch.float32)
    dummy_img_feat = torch.randn(7, img_feat_dim, dtype=torch.float32)
    dummy_param_feat = torch.randn(7, param_feat_dim, dtype=torch.float32)

    # Export encoder.onnx (batch 1, dynamic H/W as multiples of 14 -> [1, 768])
    gh = torch.export.Dim("gh", min=ENCODER_MIN_GRID, max=64)
    gw = torch.export.Dim("gw", min=ENCODER_MIN_GRID, max=64)
    torch.onnx.export(
        encoder_cpu,
        (dummy_image,),
        str(encoder_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["embedding"],
        dynamic_shapes={"image": {2: ENCODER_PATCH_SIZE * gh, 3: ENCODER_PATCH_SIZE * gw}},
        external_data=False,
    )
    _ensure_single_file_onnx(encoder_path)

    # Export scorer.onnx (dynamic batch axis N on both inputs and output)
    batch_dim = torch.export.Dim("N", min=1, max=4096)
    torch.onnx.export(
        scorer_cpu,
        (dummy_img_feat, dummy_param_feat),
        str(scorer_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["image_features", "param_features"],
        output_names=["score"],
        dynamic_shapes={
            "image_features": {0: batch_dim},
            "param_features": {0: batch_dim},
        },
        external_data=False,
    )
    _ensure_single_file_onnx(scorer_path)

    # Validate both ONNX graphs
    enc_model = onnx.load(str(encoder_path))
    onnx.checker.check_model(enc_model)

    scr_model = onnx.load(str(scorer_path))
    onnx.checker.check_model(scr_model)

    def _describe_io(model_proto: onnx.ModelProto) -> dict[str, Any]:
        def _shape(vi: Any) -> list[int | str]:
            dims = []
            for d in vi.type.tensor_type.shape.dim:
                if d.dim_param:
                    dims.append(d.dim_param)
                else:
                    dims.append(int(d.dim_value))
            return dims

        return {
            "opset": [int(op.version) for op in model_proto.opset_import],
            "inputs": [
                {
                    "name": inp.name,
                    "dtype": TensorProto.DataType.Name(inp.type.tensor_type.elem_type),
                    "shape": _shape(inp),
                }
                for inp in model_proto.graph.input
            ],
            "outputs": [
                {
                    "name": out.name,
                    "dtype": TensorProto.DataType.Name(out.type.tensor_type.elem_type),
                    "shape": _shape(out),
                }
                for out in model_proto.graph.output
            ],
        }

    return {
        "encoder": {
            "path": str(encoder_path),
            "size_mb": encoder_path.stat().st_size / (1024 * 1024),
            "checker_ok": True,
            **_describe_io(enc_model),
        },
        "scorer": {
            "path": str(scorer_path),
            "size_mb": scorer_path.stat().st_size / (1024 * 1024),
            "checker_ok": True,
            **_describe_io(scr_model),
        },
    }


def verify_onnx_parity(
    project_root: Path,
    records: list[ManifestRecord],
    cache: dict[str, Any],
    encoder: ImageEncoder,
    scorer: torch.nn.Module,
    encoder_path: Path,
    scorer_path: Path,
    num_val_images: int = 32,
) -> dict[str, Any]:
    """
    Verify numerical parity between PyTorch and ONNX Runtime (CPUExecutionProvider)
    on >= 20 validation images (< 1e-4 max abs diff) and test scorer batch sizes N = 1, 7, 100.
    """
    encoder_cpu = encoder.to("cpu").eval()
    scorer_cpu = scorer.to("cpu").eval()

    enc_sess = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
    scr_sess = ort.InferenceSession(str(scorer_path), providers=["CPUExecutionProvider"])

    splits = cache["splits"]
    val_indices = np.where(splits == "val")[0]
    sample_indices = val_indices[: min(num_val_images, len(val_indices))]

    stat_mean = cache["stat_mean"]
    stat_std = cache["stat_std"]
    param_features = cache["param_features"]

    max_enc_diff = 0.0
    max_scr_diff = 0.0

    with torch.no_grad():
        for idx in sample_indices:
            rec = records[int(idx)]
            enc_hwc, stats_hwc, orig_size = load_and_preprocess_image(project_root / rec.source_image)
            img_nchw = np.transpose(enc_hwc, (2, 0, 1))[None, :, :, :].astype(np.float32)

            # Encoder parity
            pt_emb = encoder_cpu(torch.from_numpy(img_nchw)).numpy()
            ort_emb = enc_sess.run(["embedding"], {"image": img_nchw})[0]
            enc_diff = float(np.max(np.abs(pt_emb - ort_emb)))
            max_enc_diff = max(max_enc_diff, enc_diff)

            # Scorer parity on all valid variants
            raw_s = compute_low_level_stats(stats_hwc, orig_size)
            std_s = standardize_stats(raw_s, stat_mean, stat_std, eps=STANDARDIZATION_EPS)
            img_feat = np.concatenate([ort_emb[0], std_s], axis=0).astype(np.float32)  # [806]
            vmask_i = cache["variant_mask"][int(idx)]
            par_batch = param_features[int(idx)][vmask_i].astype(np.float32)
            img_batch = np.repeat(img_feat[None, :], par_batch.shape[0], axis=0)

            pt_scr = scorer_cpu(torch.from_numpy(img_batch), torch.from_numpy(par_batch)).numpy()
            ort_scr = scr_sess.run(
                ["score"],
                {"image_features": img_batch, "param_features": par_batch},
            )[0]
            scr_diff = float(np.max(np.abs(pt_scr - ort_scr)))
            max_scr_diff = max(max_scr_diff, scr_diff)

    # Batch size tests N = 1, 7, 100
    rng = np.random.default_rng(123)
    img_feat_dim = cache["embeddings"].shape[1] + cache["std_stats"].shape[1]
    param_feat_dim = param_features.shape[2]
    batch_tests: dict[str, Any] = {}

    with torch.no_grad():
        for n in (1, 7, 100):
            img_in = rng.standard_normal((n, img_feat_dim)).astype(np.float32)
            par_in = rng.standard_normal((n, param_feat_dim)).astype(np.float32)
            pt_out = scorer_cpu(torch.from_numpy(img_in), torch.from_numpy(par_in)).numpy()
            ort_out = scr_sess.run(
                ["score"],
                {"image_features": img_in, "param_features": par_in},
            )[0]
            diff = float(np.max(np.abs(pt_out - ort_out)))
            assert ort_out.shape == (n, 1), f"Unexpected shape {ort_out.shape} for N={n}"
            assert diff < 1e-4, f"Batch N={n} parity failed: diff={diff}"
            batch_tests[f"N={n}"] = {
                "output_shape": list(ort_out.shape),
                "max_abs_diff": diff,
                "passed": diff < 1e-4,
            }

    assert max_enc_diff < 1e-4, f"Encoder parity failed: max_abs_diff={max_enc_diff}"
    assert max_scr_diff < 1e-4, f"Scorer parity failed: max_abs_diff={max_scr_diff}"

    return {
        "num_val_images_checked": len(sample_indices),
        "encoder_max_abs_diff": max_enc_diff,
        "scorer_max_abs_diff": max_scr_diff,
        "parity_threshold": 1e-4,
        "passed": (max_enc_diff < 1e-4) and (max_scr_diff < 1e-4),
        "scorer_batch_tests": batch_tests,
    }


def generate_parity_test_json(
    project_root: Path,
    records: list[ManifestRecord],
    cache: dict[str, Any],
    enums: dict[str, list[str]],
    encoder_path: Path,
    scorer_path: Path,
    output_path: Path,
    num_examples: int = 3,
) -> dict[str, Any]:
    """
    Create artifacts/parity_test.json for 3 representative val images to test C# parity.
    Picks 3 val images with diverse aspect ratios and tier spreads.
    """
    enc_sess = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
    scr_sess = ort.InferenceSession(str(scorer_path), providers=["CPUExecutionProvider"])
    param_encoder = ParamEncoder(enums)

    splits = cache["splits"]
    val_indices = np.where(splits == "val")[0]
    tiers = cache["tiers"]
    orig_sizes = cache["orig_sizes"]

    # Pick 3 diverse val images (all with 7 variants): portrait, landscape, and wide tier spread
    vmask = cache["variant_mask"]
    full_val_indices = [int(i) for i in val_indices if int(vmask[i].sum()) == 7]
    chosen: list[int] = []
    portrait_candidates = [
        i
        for i in full_val_indices
        if orig_sizes[i, 0] < orig_sizes[i, 1] and 3 in tiers[i] and 0 in tiers[i]
    ]
    landscape_candidates = [
        i
        for i in full_val_indices
        if orig_sizes[i, 0] > orig_sizes[i, 1] and 3 in tiers[i] and 0 in tiers[i]
    ]
    if portrait_candidates:
        chosen.append(portrait_candidates[0])
    if landscape_candidates:
        chosen.append(landscape_candidates[0])
    for idx in val_indices:
        if len(chosen) >= num_examples:
            break
        ii = int(idx)
        if ii not in chosen and len(set(tiers[ii].tolist())) >= 3:
            chosen.append(ii)
    for idx in val_indices:
        if len(chosen) >= num_examples:
            break
        ii = int(idx)
        if ii not in chosen:
            chosen.append(ii)

    stat_mean = cache["stat_mean"]
    stat_std = cache["stat_std"]

    examples: list[dict[str, Any]] = []
    for idx in chosen[:num_examples]:
        rec = records[idx]
        enc_hwc, stats_hwc, orig_size = load_and_preprocess_image(project_root / rec.source_image)
        img_nchw = np.transpose(enc_hwc, (2, 0, 1))[None, :, :, :].astype(np.float32)

        ort_emb = enc_sess.run(["embedding"], {"image": img_nchw})[0][0]  # [768]
        raw_s = compute_low_level_stats(stats_hwc, orig_size)
        std_s = standardize_stats(raw_s, stat_mean, stat_std, eps=STANDARDIZATION_EPS)

        img_feat = np.concatenate([ort_emb, std_s], axis=0).astype(np.float32)  # [806]
        par_vecs = np.stack([param_encoder.encode(v["params"]) for v in rec.variants], axis=0)
        img_batch = np.repeat(img_feat[None, :], len(rec.variants), axis=0)
        ort_scores = scr_sess.run(
            ["score"],
            {"image_features": img_batch, "param_features": par_vecs},
        )[0][:, 0]

        variant_entries = []
        for v_i, var in enumerate(rec.variants):
            variant_entries.append({
                "variationIndex": int(var["variationIndex"]),
                "tier": int(var["tier"]),
                "params": var["params"],
                "encoded_param_features": [float(x) for x in par_vecs[v_i]],
                "onnx_score": float(ort_scores[v_i]),
            })

        examples.append({
            "sourceImage": rec.source_image,
            "split": rec.split,
            "orig_size": {"width": int(orig_size[0]), "height": int(orig_size[1])},
            "encoder_input_size": {"width": int(enc_hwc.shape[1]), "height": int(enc_hwc.shape[0])},
            "stats_input_size": {"width": int(stats_hwc.shape[1]), "height": int(stats_hwc.shape[0])},
            "raw_low_level_stats": [float(x) for x in raw_s],
            "raw_low_level_stats_by_name": {
                name: float(raw_s[k]) for k, name in enumerate(LOW_LEVEL_STAT_NAMES)
            },
            "standardized_low_level_stats": [float(x) for x in std_s],
            "embedding_first_16": [float(x) for x in ort_emb[:16]],
            "embedding_full": [float(x) for x in ort_emb],
            "variants": variant_entries,
        })

    payload = {
        "schema_version": "2.0",
        "description": (
            "Numerical parity reference for C# (.NET MAUI) preprocessing, low-level stats, "
            "parameter encoding, encoder.onnx, and scorer.onnx."
        ),
        "examples": examples,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def benchmark_quantized_encoder(
    project_root: Path,
    records: list[ManifestRecord],
    cache: dict[str, Any],
    encoder_fp32_path: Path,
    scorer_path: Path,
    onnx_dir: Path,
) -> dict[str, Any]:
    """
    Create dynamic INT8 quantized encoder (encoder_int8.onnx) and evaluate file size + val metrics
    compared against FP32 encoder.onnx.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = onnx_dir / "encoder_int8.onnx"
    quantize_dynamic(
        model_input=str(encoder_fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    onnx.checker.check_model(onnx.load(str(int8_path)))

    enc_inputs_path = project_root / "cache" / ENCODER_INPUTS_FILENAME
    cached_enc_images = load_encoder_inputs(enc_inputs_path)[0] if enc_inputs_path.exists() else None

    def _eval_onnx_pair(enc_path: Path) -> tuple[dict[str, Any], float]:
        enc_sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
        scr_sess = ort.InferenceSession(str(scorer_path), providers=["CPUExecutionProvider"])

        splits = cache["splits"]
        val_indices = np.where(splits == "val")[0]
        std_stats = cache["std_stats"]
        param_features = cache["param_features"]
        tiers = cache["tiers"]

        n_val = len(val_indices)
        n_vars = param_features.shape[1]
        scores = np.zeros((n_val, n_vars), dtype=np.float32)

        for pos, idx in enumerate(val_indices):
            if cached_enc_images is not None:
                img_nchw = (cached_enc_images[int(idx)][None, :, :, :].astype(np.float32)) / 255.0
            else:
                rec = records[int(idx)]
                enc_hwc, _, _ = load_and_preprocess_image(project_root / rec.source_image)
                img_nchw = np.transpose(enc_hwc, (2, 0, 1))[None, :, :, :].astype(np.float32)
            emb = enc_sess.run(["embedding"], {"image": img_nchw})[0][0]
            img_feat = np.concatenate([emb, std_stats[int(idx)]], axis=0).astype(np.float32)
            img_batch = np.repeat(img_feat[None, :], n_vars, axis=0)
            par_batch = param_features[int(idx)].astype(np.float32)
            scores[pos] = scr_sess.run(
                ["score"],
                {"image_features": img_batch, "param_features": par_batch},
            )[0][:, 0]

        metrics = evaluate_predictions(
            scores, tiers[val_indices], cache["variant_mask"][val_indices]
        )
        size_mb = enc_path.stat().st_size / (1024 * 1024)
        return metrics, size_mb

    fp32_metrics, fp32_mb = _eval_onnx_pair(encoder_fp32_path)
    int8_metrics, int8_mb = _eval_onnx_pair(int8_path)

    return {
        "fp32": {
            "path": str(encoder_fp32_path),
            "size_mb": fp32_mb,
            "val_metrics": fp32_metrics,
        },
        "int8_dynamic": {
            "path": str(int8_path),
            "size_mb": int8_mb,
            "size_reduction_pct": (1.0 - int8_mb / fp32_mb) * 100.0,
            "val_metrics": int8_metrics,
            "ndcg@3_delta": int8_metrics["ndcg@3"] - fp32_metrics["ndcg@3"],
            "top1_eq0_delta": int8_metrics["top1_eq0_all"] - fp32_metrics["top1_eq0_all"],
        },
    }
