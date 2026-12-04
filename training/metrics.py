"""Ranking evaluation metrics and analytical random baseline."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


_DCG3_DISCOUNTS = np.array(
    [1.0 / math.log2(2.0), 1.0 / math.log2(3.0), 1.0 / math.log2(4.0)],
    dtype=np.float64,
)


def _ndcg_at_3_single(tiers: np.ndarray, order: np.ndarray) -> float | None:
    """Compute NDCG@3 with relevance (2^tier - 1). Returns None if IDCG@3 == 0."""
    relevances = np.power(2.0, tiers.astype(np.float64)) - 1.0
    ideal = np.sort(relevances)[::-1][:3]
    idcg = float(np.sum(ideal * _DCG3_DISCOUNTS[: len(ideal)]))
    if idcg <= 0.0:
        return None
    ranked = relevances[order][:3]
    dcg = float(np.sum(ranked * _DCG3_DISCOUNTS[: len(ranked)]))
    return dcg / idcg


def evaluate_predictions(
    scores: np.ndarray,
    tiers: np.ndarray,
    variant_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute mandatory ranking metrics on a split.

    Args:
        scores: [N_images, V] float array of predicted scores
        tiers:  [N_images, V] int array of ground-truth tiers in {0, 1, 2, 3}
        variant_mask: optional [N_images, V] boolean array of valid variants
    """
    assert scores.shape == tiers.shape, f"Shape mismatch: {scores.shape} vs {tiers.shape}"
    n_images = scores.shape[0]

    ndcg_vals: list[float] = []
    top1_ge2_all = 0
    top1_ge2_elig_hits = 0
    top1_ge2_elig_total = 0
    top1_eq3_elig_hits = 0
    top1_eq3_elig_total = 0
    top1_eq0_all = 0

    for i in range(n_images):
        if variant_mask is not None:
            m = variant_mask[i]
            img_scores = scores[i][m]
            img_tiers = tiers[i][m]
        else:
            img_scores = scores[i]
            img_tiers = tiers[i]
        # Stable descending sort
        order = np.argsort(-img_scores, kind="mergesort")
        top1_tier = int(img_tiers[order[0]])

        ndcg = _ndcg_at_3_single(img_tiers, order)
        if ndcg is not None:
            ndcg_vals.append(ndcg)

        if top1_tier >= 2:
            top1_ge2_all += 1
        if np.any(img_tiers >= 2):
            top1_ge2_elig_total += 1
            if top1_tier >= 2:
                top1_ge2_elig_hits += 1
        if np.any(img_tiers == 3):
            top1_eq3_elig_total += 1
            if top1_tier == 3:
                top1_eq3_elig_hits += 1
        if top1_tier == 0:
            top1_eq0_all += 1

    return {
        "n_images": n_images,
        "n_ndcg_eligible": len(ndcg_vals),
        "n_ge2_eligible": top1_ge2_elig_total,
        "n_eq3_eligible": top1_eq3_elig_total,
        "ndcg@3": float(np.mean(ndcg_vals)) if ndcg_vals else 0.0,
        "top1_ge2_all": top1_ge2_all / n_images if n_images else 0.0,
        "top1_ge2_eligible": (
            top1_ge2_elig_hits / top1_ge2_elig_total if top1_ge2_elig_total else 0.0
        ),
        "top1_eq3_eligible": (
            top1_eq3_elig_hits / top1_eq3_elig_total if top1_eq3_elig_total else 0.0
        ),
        "top1_eq0_all": top1_eq0_all / n_images if n_images else 0.0,
    }


def evaluate_random_baseline(
    tiers: np.ndarray,
    variant_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Exact analytical expectation under uniform random permutation of each image's variants.
    """
    n_images = tiers.shape[0]
    ndcg_vals: list[float] = []
    ge2_all_sum = 0.0
    ge2_elig_sum = 0.0
    ge2_elig_cnt = 0
    eq3_elig_sum = 0.0
    eq3_elig_cnt = 0
    eq0_all_sum = 0.0

    for i in range(n_images):
        img_tiers = tiers[i][variant_mask[i]] if variant_mask is not None else tiers[i]
        k = len(img_tiers)
        discount_sum = float(np.sum(_DCG3_DISCOUNTS[: min(3, k)]))
        relevances = np.power(2.0, img_tiers.astype(np.float64)) - 1.0
        ideal = np.sort(relevances)[::-1][:3]
        idcg = float(np.sum(ideal * _DCG3_DISCOUNTS[: len(ideal)]))
        if idcg > 0.0:
            expected_dcg = float(np.mean(relevances)) * discount_sum
            ndcg_vals.append(expected_dcg / idcg)

        p_ge2 = float(np.mean(img_tiers >= 2))
        p_eq3 = float(np.mean(img_tiers == 3))
        p_eq0 = float(np.mean(img_tiers == 0))

        ge2_all_sum += p_ge2
        if np.any(img_tiers >= 2):
            ge2_elig_cnt += 1
            ge2_elig_sum += p_ge2
        if np.any(img_tiers == 3):
            eq3_elig_cnt += 1
            eq3_elig_sum += p_eq3
        eq0_all_sum += p_eq0

    return {
        "n_images": n_images,
        "n_ndcg_eligible": len(ndcg_vals),
        "n_ge2_eligible": ge2_elig_cnt,
        "n_eq3_eligible": eq3_elig_cnt,
        "ndcg@3": float(np.mean(ndcg_vals)) if ndcg_vals else 0.0,
        "top1_ge2_all": ge2_all_sum / n_images if n_images else 0.0,
        "top1_ge2_eligible": ge2_elig_sum / ge2_elig_cnt if ge2_elig_cnt else 0.0,
        "top1_eq3_eligible": eq3_elig_sum / eq3_elig_cnt if eq3_elig_cnt else 0.0,
        "top1_eq0_all": eq0_all_sum / n_images if n_images else 0.0,
    }
