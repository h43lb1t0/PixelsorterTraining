"""Neural network architectures and weighted pairwise ranking loss."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_HF_HUB_DIR = _PROJECT_ROOT / "cache" / "hf_hub"

DINOV2_MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
DINOV2_TOKEN_DIM = 384
# Embedding = [CLS token | mean of patch tokens] after the final LayerNorm
DINOV2_EMBEDDING_DIM = 2 * DINOV2_TOKEN_DIM


def _configure_hf_cache() -> None:
    _HF_HUB_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_CACHE", str(_HF_HUB_DIR))
    # Avoid network HEAD checks when weights are already cached locally
    cached_repo = _HF_HUB_DIR / f"models--timm--{DINOV2_MODEL_NAME}" / "snapshots"
    if cached_repo.exists() and any(cached_repo.iterdir()):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


class ImageEncoder(nn.Module):
    """
    DINOv2-Small (ViT-S/14) image encoder with built-in ImageNet channel normalization.

    Accepts any input size that is a multiple of 14 (aspect-preserving inputs, see
    image_stats.compute_encoder_size); the native 37x37 position embeddings are resampled
    on the fly to the actual patch grid.

    Input:  [B, 3, H, W] float32 RGB in [0.0, 1.0], H and W multiples of 14
    Output: [B, 768] float32 = [CLS token (384) | mean of patch tokens (384)]
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        _configure_hf_cache()
        import timm

        self.backbone = timm.create_model(
            DINOV2_MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=True,
        )
        self.num_prefix_tokens = int(self.backbone.num_prefix_tokens)
        self.embedding_dim = 2 * int(self.backbone.num_features)

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("imagenet_mean", mean)
        self.register_buffer("imagenet_std", std)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.imagenet_mean) / self.imagenet_std
        tokens = self.backbone.forward_features(x)  # [B, prefix + N_patches, 384], final norm applied
        cls_tok = tokens[:, 0]
        patch_mean = tokens[:, self.num_prefix_tokens :].mean(dim=1)
        return torch.cat([cls_tok, patch_mean], dim=1)

    def freeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze_last_blocks(self, num_blocks: int = 2) -> None:
        """Freeze entire backbone, then unfreeze the last `num_blocks` ViT blocks + final norm."""
        self.freeze_all()
        blocks = self.backbone.blocks
        total = len(blocks)
        start = max(0, total - num_blocks)
        for idx in range(start, total):
            for param in blocks[idx].parameters():
                param.requires_grad = True
        if hasattr(self.backbone, "norm") and self.backbone.norm is not None:
            for param in self.backbone.norm.parameters():
                param.requires_grad = True

    def set_train_mode_for_unfrozen(self, num_blocks: int = 2) -> None:
        """Keep frozen blocks in eval() mode and switch only the unfrozen tail to train() mode."""
        self.eval()
        blocks = self.backbone.blocks
        total = len(blocks)
        start = max(0, total - num_blocks)
        for idx in range(start, total):
            blocks[idx].train()
        if hasattr(self.backbone, "norm") and self.backbone.norm is not None:
            self.backbone.norm.train()


@dataclass
class ScorerConfig:
    img_in_dim: int
    param_in_dim: int
    proj_dim: int = 64
    img_hidden_dim: int | None = None
    param_hidden_dim: int | None = None
    head_hidden_1: int = 128
    head_hidden_2: int = 64
    img_dropout: float = 0.30
    param_dropout: float = 0.10
    head_dropout: float = 0.25


class ScorerNet(nn.Module):
    """
    Two-Tower Scorer MLP combining [embedding, low_level_stats] with encoded parameter features.

    Inputs:
        image_features: [N, 768 + N_stats]
        param_features: [N, N_params]
    Output:
        score: [N, 1] unbounded scalar ranking score (no sigmoid)
    """

    def __init__(self, config: ScorerConfig) -> None:
        super().__init__()
        self.config = config

        if config.img_hidden_dim is None:
            self.img_branch = nn.Sequential(
                nn.Linear(config.img_in_dim, config.proj_dim),
                nn.LayerNorm(config.proj_dim),
                nn.SiLU(),
                nn.Dropout(config.img_dropout),
            )
        else:
            self.img_branch = nn.Sequential(
                nn.Linear(config.img_in_dim, config.img_hidden_dim),
                nn.LayerNorm(config.img_hidden_dim),
                nn.SiLU(),
                nn.Dropout(config.img_dropout),
                nn.Linear(config.img_hidden_dim, config.proj_dim),
                nn.LayerNorm(config.proj_dim),
            )

        if config.param_hidden_dim is None:
            self.param_branch = nn.Sequential(
                nn.Linear(config.param_in_dim, config.proj_dim),
                nn.LayerNorm(config.proj_dim),
                nn.SiLU(),
                nn.Dropout(config.param_dropout),
            )
        else:
            self.param_branch = nn.Sequential(
                nn.Linear(config.param_in_dim, config.param_hidden_dim),
                nn.LayerNorm(config.param_hidden_dim),
                nn.SiLU(),
                nn.Dropout(config.param_dropout),
                nn.Linear(config.param_hidden_dim, config.proj_dim),
                nn.LayerNorm(config.proj_dim),
            )

        fused_dim = config.proj_dim * 3
        self.head = nn.Sequential(
            nn.Linear(fused_dim, config.head_hidden_1),
            nn.LayerNorm(config.head_hidden_1),
            nn.SiLU(),
            nn.Dropout(config.head_dropout),
            nn.Linear(config.head_hidden_1, config.head_hidden_2),
            nn.LayerNorm(config.head_hidden_2),
            nn.SiLU(),
            nn.Dropout(config.head_dropout),
            nn.Linear(config.head_hidden_2, 1),
        )

    def forward(self, image_features: torch.Tensor, param_features: torch.Tensor) -> torch.Tensor:
        img_proj = self.img_branch(image_features)
        param_proj = self.param_branch(param_features)
        fused = torch.cat([img_proj, param_proj, img_proj * param_proj], dim=-1)
        return self.head(fused)


class EnsembleScorerNet(nn.Module):
    """
    Ensemble of K ScorerNet models averaged into a single scalar ranking score.
    Preserves the exact same ONNX I/O contract: (image_features [N, D_img], param_features [N, D_par]) -> [N, 1].
    """

    def __init__(self, configs: list[ScorerConfig]) -> None:
        super().__init__()
        self.models = nn.ModuleList([ScorerNet(cfg) for cfg in configs])

    def forward(self, image_features: torch.Tensor, param_features: torch.Tensor) -> torch.Tensor:
        outputs = [m(image_features, param_features) for m in self.models]
        return torch.stack(outputs, dim=0).mean(dim=0)


class WeightedPairwiseRankingLoss(nn.Module):
    """
    LambdaRank-weighted Bradley-Terry pairwise ranking loss per image:

        L_{i,j} = w_{i,j} * log(1 + exp(-(s_i - s_j)))

    When `use_lambdarank=True` (default):
        w_{i,j} = |Delta NDCG_{i,j}|
                = (2^{tier_i} - 2^{tier_j}) * |D(rank_i) - D(rank_j)| / IDCG
        where D(r) = 1 / log2(r + 2) and ranks are computed from detached current scores.

    Normalized per image by sum(w_{i,j}); images with no valid pairs are cleanly skipped.
    """

    def __init__(self, use_lambdarank: bool = True) -> None:
        super().__init__()
        self.use_lambdarank = use_lambdarank

    def forward(
        self,
        scores: torch.Tensor,
        tiers: torch.Tensor,
        variant_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            scores: [B, V] predicted scores for up to V variants per image
            tiers:  [B, V] integer tiers in {0, 1, 2, 3} (-1 for padded slots)
            variant_mask: optional [B, V] boolean mask indicating valid variants
        """
        # Pairwise matrices: [B, V, V]
        tier_i = tiers.unsqueeze(2)
        tier_j = tiers.unsqueeze(1)
        valid_pairs = tier_i > tier_j
        if variant_mask is not None:
            valid_pairs = valid_pairs & variant_mask.unsqueeze(2) & variant_mask.unsqueeze(1)
        valid_mask = valid_pairs.to(scores.dtype)

        safe_tiers = tiers.clamp(min=0).to(scores.dtype)
        pow2 = torch.pow(2.0, safe_tiers)
        gain_diff = (pow2.unsqueeze(2) - pow2.unsqueeze(1)) * valid_mask

        if self.use_lambdarank:
            with torch.no_grad():
                b_size, n_vars = scores.shape
                masked_scores = scores.detach()
                if variant_mask is not None:
                    masked_scores = masked_scores.masked_fill(~variant_mask, float("-inf"))
                order = torch.argsort(masked_scores, dim=1, descending=True)
                ranks = torch.empty_like(order)
                rank_vals = torch.arange(n_vars, device=scores.device).unsqueeze(0).expand(b_size, -1)
                ranks.scatter_(1, order, rank_vals)

                discounts = 1.0 / torch.log2(ranks.to(scores.dtype) + 2.0)  # [B, V]
                disc_diff = torch.abs(discounts.unsqueeze(2) - discounts.unsqueeze(1))

                # Compute per-image IDCG for normalization
                gains = pow2 - 1.0
                if variant_mask is not None:
                    gains = gains.masked_fill(~variant_mask, 0.0)
                ideal_gains, _ = torch.sort(gains, dim=1, descending=True)
                ideal_discounts = 1.0 / torch.log2(
                    torch.arange(n_vars, device=scores.device, dtype=scores.dtype) + 2.0
                )
                idcg = (ideal_gains * ideal_discounts.unsqueeze(0)).sum(dim=1).clamp(min=1e-6)  # [B]

                # Add a small floor (0.05) to disc_diff so tied/adjacent pairs still receive gentle signal
                weights = gain_diff * (disc_diff + 0.05) / idcg.view(b_size, 1, 1)
        else:
            weights = gain_diff

        score_diff = scores.unsqueeze(2) - scores.unsqueeze(1)
        pair_losses = F.softplus(-score_diff) * weights

        weight_sums = weights.sum(dim=(1, 2))  # [B]
        valid_images = weight_sums > 0.0

        if not torch.any(valid_images):
            return scores.sum() * 0.0

        per_image_loss = pair_losses.sum(dim=(1, 2))[valid_images] / weight_sums[valid_images]
        return per_image_loss.mean()
