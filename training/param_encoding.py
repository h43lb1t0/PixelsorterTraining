"""Deterministic encoding of pixelsorter parameters into float32 feature vectors."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def hflip_params(params: dict[str, Any]) -> dict[str, Any]:
    """
    Return a copy of `params` transformed for an exact horizontal image flip (left <-> right).

    - RowLeftToRight <-> RowRightToLeft
    - ArbitraryAngle: theta -> (180 - theta) % 360  (sin unchanged, cos negated)
    - ColumnTopToBottom, ColumnBottomToTop, IntoMask, sortBy, masks: unchanged
    """
    flipped = dict(params)
    direction = str(params["direction"])
    if direction == "RowLeftToRight":
        flipped["direction"] = "RowRightToLeft"
    elif direction == "RowRightToLeft":
        flipped["direction"] = "RowLeftToRight"
    elif direction == "ArbitraryAngle" and params.get("arbitraryAngle") is not None:
        flipped["arbitraryAngle"] = (180.0 - float(params["arbitraryAngle"])) % 360.0
    return flipped


class ParamEncoder:
    """Encodes a manifest `params` dict into a fixed-length float32 vector per schema.json."""

    def __init__(self, enums: dict[str, list[str]]) -> None:
        self.sort_by_list: list[str] = list(enums["sortBy"])
        self.direction_list: list[str] = list(enums["direction"])
        self.combo_list: list[str] = list(enums["combinationMode"])

        self.sort_by_idx = {v: i for i, v in enumerate(self.sort_by_list)}
        self.direction_idx = {v: i for i, v in enumerate(self.direction_list)}
        self.combo_idx = {v: i for i, v in enumerate(self.combo_list)}

        self.dim = (
            len(self.sort_by_list)
            + len(self.direction_list)
            + 2  # sin, cos of arbitraryAngle
            + 4  # useSubjectMask, useCannyMask, useLuminanceMask, activeMaskCount / 3.0
            + len(self.combo_list)
            + 6  # subject(3) + canny(1) + luminance(2)
        )

    def encode(self, params: dict[str, Any]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        offset = 0

        # 1. sortBy one-hot
        sort_by = str(params["sortBy"])
        if sort_by not in self.sort_by_idx:
            raise KeyError(f"Unknown sortBy value: {sort_by}")
        vec[offset + self.sort_by_idx[sort_by]] = 1.0
        offset += len(self.sort_by_list)

        # 2. direction one-hot
        direction = str(params["direction"])
        if direction not in self.direction_idx:
            raise KeyError(f"Unknown direction value: {direction}")
        vec[offset + self.direction_idx[direction]] = 1.0
        offset += len(self.direction_list)

        # 3. arbitraryAngle sin / cos
        if direction == "ArbitraryAngle" and params.get("arbitraryAngle") is not None:
            rad = math.radians(float(params["arbitraryAngle"]))
            vec[offset] = math.sin(rad)
            vec[offset + 1] = math.cos(rad)
        offset += 2

        # 4. Mask flags + activeMaskCount / 3.0
        masks = params.get("masks") or {}
        use_subj = bool(masks.get("useSubjectMask", False))
        use_canny = bool(masks.get("useCannyMask", False))
        use_lum = bool(masks.get("useLuminanceMask", False))
        active_count = int(use_subj) + int(use_canny) + int(use_lum)

        vec[offset] = 1.0 if use_subj else 0.0
        vec[offset + 1] = 1.0 if use_canny else 0.0
        vec[offset + 2] = 1.0 if use_lum else 0.0
        vec[offset + 3] = active_count / 3.0
        offset += 4

        # 5. combinationMode one-hot (all 0.0 if missing / < 2 active masks)
        combo = masks.get("combinationMode")
        if combo is not None and active_count >= 2:
            combo_str = str(combo)
            if combo_str not in self.combo_idx:
                raise KeyError(f"Unknown combinationMode value: {combo_str}")
            vec[offset + self.combo_idx[combo_str]] = 1.0
        offset += len(self.combo_list)

        # 6. Subject mask params
        if use_subj:
            subj = masks.get("subject") or {}
            vec[offset] = float(subj.get("detectionSensitivity", 0.0)) / 100.0
            vec[offset + 1] = float(subj.get("padding", 0.0)) / 100.0
            vec[offset + 2] = 1.0 if bool(subj.get("inverted", False)) else 0.0
        offset += 3

        # 7. Canny mask params
        if use_canny:
            canny = masks.get("canny") or {}
            vec[offset] = float(canny.get("thresholdPercent", 0.0)) / 100.0
        offset += 1

        # 8. Luminance mask params
        if use_lum:
            lum = masks.get("luminance") or {}
            vec[offset] = float(lum.get("thresholdPercent", 0.0)) / 100.0
            vec[offset + 1] = 1.0 if bool(lum.get("inverted", False)) else 0.0
        offset += 2

        assert offset == self.dim
        return vec
