"""Feature correlation and diagnostic analysis for the final report."""

from __future__ import annotations

from typing import Any

import numpy as np


def analyze_parameter_correlations(
    param_features: np.ndarray,
    tiers: np.ndarray,
    splits: np.ndarray,
    param_names: list[str],
    variant_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute Pearson correlation between each parameter feature and variant tier
    (plus within-image mean-centered tier to isolate parameter effect cleanly).
    """
    tr_mask = splits == "train"
    va_mask = splits == "val"

    def _corr_table(
        p_arr: np.ndarray, t_arr: np.ndarray, vm_arr: np.ndarray | None
    ) -> list[dict[str, Any]]:
        xs: list[np.ndarray] = []
        ys_raw: list[np.ndarray] = []
        ys_cen: list[np.ndarray] = []
        for i in range(p_arr.shape[0]):
            m = vm_arr[i] if vm_arr is not None else np.ones(p_arr.shape[1], dtype=bool)
            ti = t_arr[i][m].astype(np.float64)
            xs.append(p_arr[i][m].astype(np.float64))
            ys_raw.append(ti)
            ys_cen.append(ti - ti.mean())

        x = np.concatenate(xs, axis=0)
        y_raw = np.concatenate(ys_raw, axis=0)
        y_cen = np.concatenate(ys_cen, axis=0)

        rows: list[dict[str, Any]] = []
        for j, name in enumerate(param_names):
            col = x[:, j]
            std_x = float(np.std(col))
            if std_x < 1e-12:
                r_raw, r_cen = 0.0, 0.0
            else:
                r_raw = float(np.corrcoef(col, y_raw)[0, 1])
                r_cen = float(np.corrcoef(col, y_cen)[0, 1])
            active_mask = col > 0.0
            mean_tier_when_active = float(y_raw[active_mask].mean()) if np.any(active_mask) else 0.0
            rows.append({
                "feature": name,
                "corr_within_image_tier": r_cen,
                "corr_raw_tier": r_raw,
                "active_fraction": float(np.mean(active_mask)),
                "mean_tier_when_active": mean_tier_when_active,
            })
        rows.sort(key=lambda r: abs(r["corr_within_image_tier"]), reverse=True)
        return rows

    train_corrs = _corr_table(
        param_features[tr_mask],
        tiers[tr_mask],
        variant_mask[tr_mask] if variant_mask is not None else None,
    )
    val_corrs = _corr_table(
        param_features[va_mask],
        tiers[va_mask],
        variant_mask[va_mask] if variant_mask is not None else None,
    )

    return {
        "top_positive_train": sorted(
            train_corrs, key=lambda r: r["corr_within_image_tier"], reverse=True
        )[:8],
        "top_negative_train": sorted(
            train_corrs, key=lambda r: r["corr_within_image_tier"]
        )[:8],
        "weakest_train": sorted(
            train_corrs, key=lambda r: abs(r["corr_within_image_tier"])
        )[:6],
        "top_by_abs_val": val_corrs[:10],
    }
