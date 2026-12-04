"""Extract and cache frozen DINOv2-Small embeddings, low-level image statistics, and hflip train augmentation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .dataset_schema import ManifestRecord
from .image_stats import (
    LOW_LEVEL_STAT_NAMES,
    STANDARDIZATION_EPS,
    compute_low_level_stats,
    load_and_preprocess_image,
    standardize_stats,
)
from .models import ImageEncoder
from .param_encoding import ParamEncoder, hflip_params


def build_feature_cache(
    project_root: Path,
    records: list[ManifestRecord],
    enums: dict[str, list[str]],
    cache_path: Path,
    batch_size: int = 64,
    num_workers: int = 8,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """
    Compute 384-d DINOv2-Small embeddings, 38 raw/standardized low-level stats,
    encoded parameter features, tiers, and exact horizontal-flip counterparts for
    the train split. Saves to cache_path (.npz) plus cache/resized_224.npy.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = ImageEncoder(pretrained=True).to(device)
    encoder.eval()

    param_encoder = ParamEncoder(enums)
    n_images = len(records)
    n_stats = len(LOW_LEVEL_STAT_NAMES)
    max_variants = max(len(r.variants) for r in records)

    embeddings = np.zeros((n_images, encoder.embedding_dim), dtype=np.float32)
    raw_stats = np.zeros((n_images, n_stats), dtype=np.float32)
    orig_sizes = np.zeros((n_images, 2), dtype=np.int32)
    resized_u8 = np.empty((n_images, 3, 224, 224), dtype=np.uint8)
    param_features = np.zeros((n_images, max_variants, param_encoder.dim), dtype=np.float32)
    tiers = np.full((n_images, max_variants), -1, dtype=np.int64)
    variant_mask = np.zeros((n_images, max_variants), dtype=bool)
    splits = np.array([r.split for r in records], dtype="<U16")

    train_mask = splits == "train"
    if not np.any(train_mask):
        raise ValueError("No records with split == 'train' found!")
    train_indices = np.where(train_mask)[0]
    n_train = len(train_indices)

    hflip_param_features = np.zeros((n_train, max_variants, param_encoder.dim), dtype=np.float32)

    train_pos = 0
    for i, rec in enumerate(records):
        is_train = rec.split == "train"
        for v_idx, var in enumerate(rec.variants):
            tiers[i, v_idx] = int(var["tier"])
            param_features[i, v_idx] = param_encoder.encode(var["params"])
            variant_mask[i, v_idx] = True
            if is_train:
                hflip_param_features[train_pos, v_idx] = param_encoder.encode(
                    hflip_params(var["params"])
                )
        if is_train:
            train_pos += 1

    resized_path = cache_path.parent / "resized_224.npy"
    reused_resized = False
    reused_stats = False
    if resized_path.exists() and cache_path.exists():
        prev = np.load(cache_path, allow_pickle=False)
        prev_sources = prev["source_images"].tolist()
        cur_sources = [r.source_image for r in records]
        if prev_sources == cur_sources:
            cached_u8 = np.load(resized_path)
            if cached_u8.shape == (n_images, 3, 224, 224):
                resized_u8 = cached_u8
                orig_sizes = prev["orig_sizes"].astype(np.int32)
                reused_resized = True
                if prev["raw_stats"].shape == (n_images, n_stats):
                    raw_stats = prev["raw_stats"].astype(np.float32)
                    reused_stats = True
                    print(
                        f"[Cache] Reusing pre-resized 224x224 images and {n_stats} raw stats for {n_images} images",
                        flush=True,
                    )
                else:
                    print(
                        f"[Cache] Reusing pre-resized 224x224 images; recomputing {n_stats} low-level stats...",
                        flush=True,
                    )

    if not reused_resized:
        def _process_one(idx_rec: tuple[int, ManifestRecord]) -> tuple[int, np.ndarray, tuple[int, int], np.ndarray]:
            idx, rec = idx_rec
            img_path = project_root / rec.source_image
            rgb_hwc, orig_size = load_and_preprocess_image(img_path)
            stats = compute_low_level_stats(rgb_hwc, orig_size)
            u8_chw = np.transpose(np.rint(rgb_hwc * 255.0).astype(np.uint8), (2, 0, 1))
            return idx, u8_chw, orig_size, stats

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for count, (idx, u8_chw, orig_size, stats) in enumerate(
                pool.map(_process_one, enumerate(records)), start=1
            ):
                resized_u8[idx] = u8_chw
                orig_sizes[idx] = orig_size
                raw_stats[idx] = stats
                if count % 350 == 0 or count == n_images:
                    print(f"[Cache] Preprocessed {count}/{n_images} images", flush=True)
    elif not reused_stats:
        def _stats_from_u8(idx: int) -> tuple[int, np.ndarray]:
            rgb_hwc = np.transpose(resized_u8[idx], (1, 2, 0)).astype(np.float32) / 255.0
            osize = (int(orig_sizes[idx, 0]), int(orig_sizes[idx, 1]))
            return idx, compute_low_level_stats(rgb_hwc, osize)

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for idx, stats in pool.map(_stats_from_u8, range(n_images)):
                raw_stats[idx] = stats

    # Compute exact horizontal-flip low-level stats for train split
    hflip_raw_stats = np.zeros((n_train, n_stats), dtype=np.float32)

    def _hflip_stats_one(pos_idx: tuple[int, int]) -> tuple[int, np.ndarray]:
        pos, idx = pos_idx
        rgb_hwc = np.transpose(resized_u8[idx], (1, 2, 0)).astype(np.float32) / 255.0
        rgb_flipped = rgb_hwc[:, ::-1, :]
        osize = (int(orig_sizes[idx, 0]), int(orig_sizes[idx, 1]))
        return pos, compute_low_level_stats(rgb_flipped, osize)

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for pos, stats in pool.map(_hflip_stats_one, enumerate(train_indices.tolist())):
            hflip_raw_stats[pos] = stats

    # Run ImageEncoder on GPU in batches (original images)
    with torch.no_grad():
        for start in range(0, n_images, batch_size):
            end = min(start + batch_size, n_images)
            inp = torch.from_numpy(resized_u8[start:end]).to(device, dtype=torch.float32) / 255.0
            embeddings[start:end] = encoder(inp).cpu().numpy()

    # Run ImageEncoder on GPU in batches (horizontally flipped train images)
    hflip_embeddings = np.zeros((n_train, encoder.embedding_dim), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            idx_slice = train_indices[start:end]
            inp = torch.from_numpy(resized_u8[idx_slice]).to(device, dtype=torch.float32) / 255.0
            inp_flipped = torch.flip(inp, dims=[3])
            hflip_embeddings[start:end] = encoder(inp_flipped).cpu().numpy()

    # Standardize low-level stats strictly on train split (original + hflip train for symmetric grid stats)
    train_all_raw_stats = np.concatenate([raw_stats[train_mask], hflip_raw_stats], axis=0)
    stat_mean = train_all_raw_stats.mean(axis=0, dtype=np.float64).astype(np.float32)
    stat_std = train_all_raw_stats.std(axis=0, ddof=0, dtype=np.float64).astype(np.float32)
    std_stats = standardize_stats(raw_stats, stat_mean, stat_std, eps=STANDARDIZATION_EPS)
    hflip_std_stats = standardize_stats(hflip_raw_stats, stat_mean, stat_std, eps=STANDARDIZATION_EPS)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not reused_resized:
        np.save(resized_path, resized_u8)
    np.savez_compressed(
        cache_path,
        embeddings=embeddings,
        raw_stats=raw_stats,
        std_stats=std_stats,
        stat_mean=stat_mean,
        stat_std=stat_std,
        orig_sizes=orig_sizes,
        param_features=param_features,
        tiers=tiers,
        variant_mask=variant_mask,
        splits=splits,
        source_images=np.array([r.source_image for r in records], dtype=str),
        hflip_embeddings=hflip_embeddings,
        hflip_raw_stats=hflip_raw_stats,
        hflip_std_stats=hflip_std_stats,
        hflip_param_features=hflip_param_features,
    )

    return {
        "embeddings": embeddings,
        "raw_stats": raw_stats,
        "std_stats": std_stats,
        "stat_mean": stat_mean,
        "stat_std": stat_std,
        "orig_sizes": orig_sizes,
        "param_features": param_features,
        "tiers": tiers,
        "variant_mask": variant_mask,
        "splits": splits,
        "source_images": [r.source_image for r in records],
        "hflip_embeddings": hflip_embeddings,
        "hflip_raw_stats": hflip_raw_stats,
        "hflip_std_stats": hflip_std_stats,
        "hflip_param_features": hflip_param_features,
    }


def load_feature_cache(cache_path: Path) -> dict[str, Any]:
    """Load cached embeddings, stats, parameter vectors, and metadata from .npz."""
    data = np.load(cache_path, allow_pickle=False)
    out: dict[str, Any] = {
        "embeddings": data["embeddings"],
        "raw_stats": data["raw_stats"],
        "std_stats": data["std_stats"],
        "stat_mean": data["stat_mean"],
        "stat_std": data["stat_std"],
        "orig_sizes": data["orig_sizes"],
        "param_features": data["param_features"],
        "tiers": data["tiers"],
        "variant_mask": data["variant_mask"],
        "splits": data["splits"],
        "source_images": data["source_images"].tolist(),
    }
    if "hflip_embeddings" in data:
        out["hflip_embeddings"] = data["hflip_embeddings"]
        out["hflip_raw_stats"] = data["hflip_raw_stats"]
        out["hflip_std_stats"] = data["hflip_std_stats"]
        out["hflip_param_features"] = data["hflip_param_features"]
    return out
