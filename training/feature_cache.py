"""Extract and cache frozen DINOv2-Small embeddings, low-level image statistics, and hflip train augmentation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .dataset_schema import ManifestRecord
from .image_stats import (
    ENCODER_PATCH_BUDGET,
    LOW_LEVEL_STAT_NAMES,
    STANDARDIZATION_EPS,
    STATS_LONG_SIDE,
    compute_low_level_stats,
    load_and_preprocess_image,
    standardize_stats,
)
from .models import ImageEncoder
from .param_encoding import ParamEncoder, hflip_params

# Bump whenever preprocessing / embedding definition changes so stale caches are rebuilt.
CACHE_VERSION = 2
ENCODER_INPUTS_FILENAME = "encoder_inputs.npz"


# ---------------------------------------------------------------------------
# Variable-size encoder input storage (aspect-preserving images have different H x W)
# ---------------------------------------------------------------------------


def save_encoder_inputs(path: Path, images_chw_u8: list[np.ndarray]) -> None:
    """Store a list of [3, H_i, W_i] uint8 images as one flat buffer + offsets + shapes."""
    shapes = np.array([img.shape[1:] for img in images_chw_u8], dtype=np.int32)  # [N, 2] (H, W)
    sizes = np.array([img.size for img in images_chw_u8], dtype=np.int64)
    offsets = np.zeros(len(images_chw_u8) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    flat = np.empty(int(offsets[-1]), dtype=np.uint8)
    for i, img in enumerate(images_chw_u8):
        flat[offsets[i] : offsets[i + 1]] = img.ravel()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, pixels=flat, offsets=offsets, shapes=shapes)


def load_encoder_inputs(path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """Load images saved by save_encoder_inputs. Returns (list of [3, H, W] uint8, shapes [N, 2])."""
    data = np.load(path, allow_pickle=False)
    flat = data["pixels"]
    offsets = data["offsets"]
    shapes = data["shapes"]
    images = [
        flat[offsets[i] : offsets[i + 1]].reshape(3, int(shapes[i, 0]), int(shapes[i, 1]))
        for i in range(len(shapes))
    ]
    return images, shapes


def make_shape_batches(
    indices: np.ndarray,
    shapes: np.ndarray,
    batch_size: int,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """
    Group `indices` into batches whose images all share the same (H, W).
    If `rng` is given, indices are shuffled within each shape group and the batch order is shuffled.
    """
    groups: dict[tuple[int, int], list[int]] = {}
    for idx in indices.tolist():
        key = (int(shapes[idx, 0]), int(shapes[idx, 1]))
        groups.setdefault(key, []).append(idx)

    batches: list[np.ndarray] = []
    for key in sorted(groups):
        members = np.array(groups[key], dtype=np.int64)
        if rng is not None:
            rng.shuffle(members)
        for start in range(0, len(members), batch_size):
            batches.append(members[start : start + batch_size])
    if rng is not None:
        order = rng.permutation(len(batches))
        batches = [batches[i] for i in order]
    return batches


def stack_u8_batch(images: list[np.ndarray], batch_idx: np.ndarray, hflip: np.ndarray | None = None) -> np.ndarray:
    """Stack same-shape [3, H, W] uint8 images; optionally mirror rows where hflip[i] is True."""
    out = np.stack([images[int(i)] for i in batch_idx], axis=0)
    if hflip is not None and np.any(hflip):
        out[hflip] = out[hflip][:, :, :, ::-1]
    return out


# ---------------------------------------------------------------------------
# Cache building
# ---------------------------------------------------------------------------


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
    Compute 768-d DINOv2-Small embeddings (CLS + mean patch token) on aspect-preserving inputs,
    38 raw/standardized low-level stats on a higher-resolution stats image, encoded parameter
    features, tiers, and exact horizontal-flip counterparts for the train split.
    Saves to cache_path (.npz) plus cache/encoder_inputs.npz.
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
    enc_images: list[np.ndarray] = [np.empty(0, dtype=np.uint8)] * n_images
    param_features = np.zeros((n_images, max_variants, param_encoder.dim), dtype=np.float32)
    tiers = np.full((n_images, max_variants), -1, dtype=np.int64)
    variant_mask = np.zeros((n_images, max_variants), dtype=bool)
    splits = np.array([r.split for r in records], dtype="<U16")

    train_mask = splits == "train"
    if not np.any(train_mask):
        raise ValueError("No records with split == 'train' found!")
    train_indices = np.where(train_mask)[0]
    n_train = len(train_indices)
    train_pos_of = {int(idx): pos for pos, idx in enumerate(train_indices.tolist())}

    hflip_param_features = np.zeros((n_train, max_variants, param_encoder.dim), dtype=np.float32)
    hflip_raw_stats = np.zeros((n_train, n_stats), dtype=np.float32)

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

    # Decode + resize + stats (original and, for train, horizontally mirrored stats image)
    def _process_one(
        idx_rec: tuple[int, ManifestRecord],
    ) -> tuple[int, np.ndarray, tuple[int, int], np.ndarray, np.ndarray | None]:
        idx, rec = idx_rec
        enc_hwc, stats_hwc, orig_size = load_and_preprocess_image(project_root / rec.source_image)
        stats = compute_low_level_stats(stats_hwc, orig_size)
        flip_stats = (
            compute_low_level_stats(stats_hwc[:, ::-1, :], orig_size) if rec.split == "train" else None
        )
        u8_chw = np.ascontiguousarray(
            np.transpose(np.rint(enc_hwc * 255.0).astype(np.uint8), (2, 0, 1))
        )
        return idx, u8_chw, orig_size, stats, flip_stats

    print(
        f"[Cache] Preprocessing {n_images} images (encoder: aspect-preserving ~{ENCODER_PATCH_BUDGET} patches, "
        f"stats: long side {STATS_LONG_SIDE}px)...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for count, (idx, u8_chw, orig_size, stats, flip_stats) in enumerate(
            pool.map(_process_one, enumerate(records)), start=1
        ):
            enc_images[idx] = u8_chw
            orig_sizes[idx] = orig_size
            raw_stats[idx] = stats
            if flip_stats is not None:
                hflip_raw_stats[train_pos_of[idx]] = flip_stats
            if count % 350 == 0 or count == n_images:
                print(f"[Cache] Preprocessed {count}/{n_images} images", flush=True)

    enc_shapes = np.array([img.shape[1:] for img in enc_images], dtype=np.int32)
    n_shapes = len({(int(h), int(w)) for h, w in enc_shapes})
    print(f"[Cache] {n_shapes} distinct encoder input shapes", flush=True)

    # Run ImageEncoder on GPU in same-shape batches (original images, all splits)
    with torch.no_grad():
        for b_idx in make_shape_batches(np.arange(n_images), enc_shapes, batch_size):
            inp = torch.from_numpy(stack_u8_batch(enc_images, b_idx)).to(device, dtype=torch.float32) / 255.0
            embeddings[b_idx] = encoder(inp).cpu().numpy()

    # Horizontally flipped train images
    hflip_embeddings = np.zeros((n_train, encoder.embedding_dim), dtype=np.float32)
    with torch.no_grad():
        for b_idx in make_shape_batches(train_indices, enc_shapes, batch_size):
            inp = torch.from_numpy(stack_u8_batch(enc_images, b_idx)).to(device, dtype=torch.float32) / 255.0
            inp_flipped = torch.flip(inp, dims=[3])
            out = encoder(inp_flipped).cpu().numpy()
            for k, idx in enumerate(b_idx.tolist()):
                hflip_embeddings[train_pos_of[idx]] = out[k]

    # Standardize low-level stats strictly on train split (original + hflip train for symmetric grid stats)
    train_all_raw_stats = np.concatenate([raw_stats[train_mask], hflip_raw_stats], axis=0)
    stat_mean = train_all_raw_stats.mean(axis=0, dtype=np.float64).astype(np.float32)
    stat_std = train_all_raw_stats.std(axis=0, ddof=0, dtype=np.float64).astype(np.float32)
    std_stats = standardize_stats(raw_stats, stat_mean, stat_std, eps=STANDARDIZATION_EPS)
    hflip_std_stats = standardize_stats(hflip_raw_stats, stat_mean, stat_std, eps=STANDARDIZATION_EPS)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_encoder_inputs(cache_path.parent / ENCODER_INPUTS_FILENAME, enc_images)
    np.savez_compressed(
        cache_path,
        cache_version=np.array(CACHE_VERSION, dtype=np.int64),
        embeddings=embeddings,
        raw_stats=raw_stats,
        std_stats=std_stats,
        stat_mean=stat_mean,
        stat_std=stat_std,
        orig_sizes=orig_sizes,
        enc_shapes=enc_shapes,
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

    return load_feature_cache(cache_path)


def load_feature_cache(cache_path: Path) -> dict[str, Any]:
    """Load cached embeddings, stats, parameter vectors, and metadata from .npz."""
    data = np.load(cache_path, allow_pickle=False)
    out: dict[str, Any] = {
        "cache_version": int(data["cache_version"]) if "cache_version" in data else 1,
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
    if "enc_shapes" in data:
        out["enc_shapes"] = data["enc_shapes"]
    if "hflip_embeddings" in data:
        out["hflip_embeddings"] = data["hflip_embeddings"]
        out["hflip_raw_stats"] = data["hflip_raw_stats"]
        out["hflip_std_stats"] = data["hflip_std_stats"]
        out["hflip_param_features"] = data["hflip_param_features"]
    return out
