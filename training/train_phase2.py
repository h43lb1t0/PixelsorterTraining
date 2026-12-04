"""Phase 2 optional training: cautious unfreezing of the last 1-2 DINOv2-Small ViT blocks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .image_stats import load_and_preprocess_image
from .metrics import evaluate_predictions
from .models import (
    EnsembleScorerNet,
    ImageEncoder,
    ScorerConfig,
    ScorerNet,
    WeightedPairwiseRankingLoss,
)
from .train_phase1 import set_seed


def _preload_resized_uint8(project_root: Path, source_images: list[str]) -> np.ndarray:
    """Preload all 224x224 EXIF-oriented RGB images as uint8 [N, 3, 224, 224]."""
    n = len(source_images)
    arr = np.empty((n, 3, 224, 224), dtype=np.uint8)
    for i, rel in enumerate(source_images):
        rgb_hwc, _ = load_and_preprocess_image(project_root / rel)
        arr[i] = np.transpose(np.rint(rgb_hwc * 255.0).astype(np.uint8), (2, 0, 1))
    return arr


@torch.no_grad()
def _eval_end_to_end(
    encoder: ImageEncoder,
    scorer: nn.Module,
    imgs_u8: np.ndarray,
    std_stats: np.ndarray,
    param_features: np.ndarray,
    tiers: np.ndarray,
    variant_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    encoder.eval()
    scorer.eval()
    n_images, n_variants, p_dim = param_features.shape
    preds = np.zeros((n_images, n_variants), dtype=np.float32)

    for start in range(0, n_images, batch_size):
        end = min(start + batch_size, n_images)
        b_size = end - start
        img_t = torch.from_numpy(imgs_u8[start:end]).to(device, dtype=torch.float32) / 255.0
        emb = encoder(img_t)  # [B, 384]
        stats_t = torch.from_numpy(std_stats[start:end]).to(device, dtype=torch.float32)
        img_feat = torch.cat([emb, stats_t], dim=1)
        img_dim = img_feat.shape[1]

        img_rep = img_feat.unsqueeze(1).expand(b_size, n_variants, img_dim).reshape(-1, img_dim)
        par_t = torch.from_numpy(param_features[start:end]).to(device).reshape(-1, p_dim)
        scores = scorer(img_rep, par_t).reshape(b_size, n_variants)
        preds[start:end] = scores.cpu().numpy()

    return evaluate_predictions(preds, tiers, variant_mask)


def run_phase2_finetuning(
    project_root: Path,
    cache: dict[str, Any],
    phase1_ckpt_path: Path,
    phase2_ckpt_path: Path,
    num_unfrozen_blocks: int = 2,
    backbone_lr: float = 1e-5,
    scorer_lr: float = 1e-4,
    weight_decay: float = 1e-2,
    batch_size: int = 24,
    max_epochs: int = 18,
    patience: int = 6,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """
    Test cautious fine-tuning of the last `num_unfrozen_blocks` DINOv2-Small ViT blocks
    with exact horizontal-flip symmetry augmentation (p=0.5) on the train split.
    Adopt ONLY if BOTH val_ndcg@3 improves AND val top1_eq0_all improves over Phase 1.
    """
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    p1_ckpt = torch.load(phase1_ckpt_path, map_location="cpu", weights_only=False)
    p1_val = p1_ckpt["val_metrics"]
    scorer_cfg = ScorerConfig(**p1_ckpt["scorer_config"])

    resized_cache_path = project_root / "cache" / "resized_224.npy"
    if resized_cache_path.exists():
        print(f"[Phase 2] Loading pre-resized images from {resized_cache_path}...")
        imgs_u8 = np.load(resized_cache_path)
    else:
        print(f"[Phase 2] Preloading {len(cache['source_images'])} resized RGB images into RAM...")
        imgs_u8 = _preload_resized_uint8(project_root, cache["source_images"])

    splits = cache["splits"]
    tr_mask = splits == "train"
    va_mask = splits == "val"
    te_mask = splits == "test"

    std_stats = cache["std_stats"].astype(np.float32)
    param_features = cache["param_features"].astype(np.float32)
    tiers = cache["tiers"].astype(np.int64)
    variant_mask = cache["variant_mask"].astype(bool)

    tr_imgs = imgs_u8[tr_mask]
    tr_stats = std_stats[tr_mask]
    tr_par = param_features[tr_mask]
    tr_tiers = tiers[tr_mask]
    tr_vmask = variant_mask[tr_mask]

    has_hflip = "hflip_std_stats" in cache and "hflip_param_features" in cache
    tr_hflip_stats = cache["hflip_std_stats"].astype(np.float32) if has_hflip else None
    tr_hflip_par = cache["hflip_param_features"].astype(np.float32) if has_hflip else None

    encoder = ImageEncoder(pretrained=True).to(device)
    encoder.unfreeze_last_blocks(num_blocks=num_unfrozen_blocks)
    is_ensemble = bool(p1_ckpt.get("is_ensemble", False))
    n_folds = int(p1_ckpt.get("n_folds", 1))
    if is_ensemble:
        scorer: nn.Module = EnsembleScorerNet([scorer_cfg for _ in range(n_folds)]).to(device)
    else:
        scorer = ScorerNet(scorer_cfg).to(device)
    scorer.load_state_dict(p1_ckpt["scorer_state_dict"])

    scorer_wd = float(p1_ckpt.get("train_hparams", {}).get("weight_decay", weight_decay))
    criterion = WeightedPairwiseRankingLoss()
    backbone_params = [p for p in encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": scorer.parameters(), "lr": scorer_lr, "weight_decay": scorer_wd},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-7
    )

    tr_positions = np.arange(tr_imgs.shape[0], dtype=np.int64)
    tr_ds = TensorDataset(torch.from_numpy(tr_positions))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    rng = np.random.default_rng(seed)

    best_val_ndcg = -1.0
    best_epoch = -1
    best_val_metrics: dict[str, Any] = {}
    best_enc_state: dict[str, torch.Tensor] | None = None
    best_scr_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        # Keep frozen backbone blocks strictly in eval() mode
        encoder.set_train_mode_for_unfrozen(num_blocks=num_unfrozen_blocks)
        scorer.train()

        total_loss = 0.0
        n_batches = 0

        for (b_pos_t,) in tr_loader:
            b_pos = b_pos_t.numpy()
            b_imgs_np = tr_imgs[b_pos].copy()
            b_stats_np = tr_stats[b_pos].copy()
            b_par_np = tr_par[b_pos].copy()

            if has_hflip and tr_hflip_stats is not None and tr_hflip_par is not None:
                flip_mask = rng.random(len(b_pos)) < 0.5
                if np.any(flip_mask):
                    b_imgs_np[flip_mask] = b_imgs_np[flip_mask, :, :, ::-1]
                    b_stats_np[flip_mask] = tr_hflip_stats[b_pos[flip_mask]]
                    b_par_np[flip_mask] = tr_hflip_par[b_pos[flip_mask]]

            b_imgs = torch.from_numpy(b_imgs_np).to(device, dtype=torch.float32) / 255.0
            b_stats = torch.from_numpy(b_stats_np).to(device, dtype=torch.float32)
            b_par = torch.from_numpy(b_par_np).to(device, dtype=torch.float32)
            b_tiers = torch.from_numpy(tr_tiers[b_pos]).to(device, dtype=torch.long)
            b_vmask = torch.from_numpy(tr_vmask[b_pos]).to(device, dtype=torch.bool)

            b_size, n_variants, p_dim = b_par.shape

            optimizer.zero_grad(set_to_none=True)
            emb = encoder(b_imgs)
            img_feat = torch.cat([emb, b_stats], dim=1)
            img_dim = img_feat.shape[1]

            img_rep = img_feat.unsqueeze(1).expand(b_size, n_variants, img_dim).reshape(-1, img_dim)
            par_flat = b_par.reshape(-1, p_dim)
            scores = scorer(img_rep, par_flat).reshape(b_size, n_variants)
            loss = criterion(scores, b_tiers, b_vmask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone_params) + list(scorer.parameters()), max_norm=2.0
            )
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(1, n_batches)

        val_metrics = _eval_end_to_end(
            encoder,
            scorer,
            imgs_u8[va_mask],
            std_stats[va_mask],
            param_features[va_mask],
            tiers[va_mask],
            variant_mask[va_mask],
            device,
        )
        val_ndcg = val_metrics["ndcg@3"]
        print(
            f"[Phase 2 | ep {epoch:2d}/{max_epochs}] loss={avg_loss:.4f} | "
            f"val_ndcg={val_ndcg:.4f} | top1>=2={val_metrics['top1_ge2_all']:.4f} | "
            f"top1==3={val_metrics['top1_eq3_eligible']:.4f} | top1==0={val_metrics['top1_eq0_all']:.4f}"
        )

        if val_ndcg > best_val_ndcg + 1e-6:
            best_val_ndcg = val_ndcg
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_enc_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
            best_scr_state = {k: v.detach().cpu().clone() for k, v in scorer.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    assert best_enc_state is not None and best_scr_state is not None
    encoder.load_state_dict(best_enc_state)
    scorer.load_state_dict(best_scr_state)

    train_metrics = _eval_end_to_end(
        encoder,
        scorer,
        imgs_u8[tr_mask],
        std_stats[tr_mask],
        param_features[tr_mask],
        tiers[tr_mask],
        variant_mask[tr_mask],
        device,
    )
    test_metrics = None
    if np.any(te_mask):
        test_metrics = _eval_end_to_end(
            encoder,
            scorer,
            imgs_u8[te_mask],
            std_stats[te_mask],
            param_features[te_mask],
            tiers[te_mask],
            variant_mask[te_mask],
            device,
        )

    ndcg_improved = best_val_metrics["ndcg@3"] > p1_val["ndcg@3"]
    failure_improved = best_val_metrics["top1_eq0_all"] < p1_val["top1_eq0_all"]
    adopted = bool(ndcg_improved and failure_improved)

    result = {
        "adopted": adopted,
        "ndcg_improved": ndcg_improved,
        "failure_rate_improved": failure_improved,
        "best_epoch": best_epoch,
        "num_unfrozen_blocks": num_unfrozen_blocks,
        "backbone_lr": backbone_lr,
        "scorer_lr": scorer_lr,
        "phase1_val_ndcg@3": p1_val["ndcg@3"],
        "phase2_val_ndcg@3": best_val_metrics["ndcg@3"],
        "phase1_val_top1_eq0": p1_val["top1_eq0_all"],
        "phase2_val_top1_eq0": best_val_metrics["top1_eq0_all"],
        "train_metrics": train_metrics,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }

    phase2_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "phase": 2,
            "is_ensemble": is_ensemble,
            "n_folds": n_folds,
            "adopted": adopted,
            "best_epoch": best_epoch,
            "scorer_config": p1_ckpt["scorer_config"],
            "encoder_state_dict": best_enc_state,
            "scorer_state_dict": best_scr_state,
            "train_metrics": train_metrics,
            "val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "comparison": result,
        },
        phase2_ckpt_path,
    )
    return result
