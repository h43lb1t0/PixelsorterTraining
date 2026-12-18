"""
CLI script to suggest optimal Pixelsorter parameters for a given image using the
exported ONNX models (encoder.onnx + scorer.onnx) without requiring PyTorch.

Features:
  - 2-stage search: stratified sampling across sortBy x direction + local numeric refinement
  - Diverse top-k selection (default: at most 1 result per sortBy so Lightness doesn't crowd out alternatives)
  - Optional --sort-by / --exclude-sort-by filters

Usage:
    uv run python predict_params.py path/to/image.jpg
    uv run python predict_params.py path/to/image.jpg --exclude-sort-by Lightness --top-k 5
    uv run python predict_params.py path/to/image.jpg --candidates 2000 --top-k 5 --no-diverse
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import onnxruntime as ort

from training.image_stats import (
    compute_low_level_stats,
    load_and_preprocess_image,
    standardize_stats,
)
from training.param_encoding import ParamEncoder


def sample_random_params(
    schema: dict[str, Any],
    rng: random.Random,
    forced_sort_by: str | None = None,
    forced_direction: str | None = None,
    allowed_sort_by: list[str] | None = None,
) -> dict[str, Any]:
    """
    Sample a valid random Pixelsorter parameter dictionary matching the app's
    parameter space and distribution (0, 1, or 2 masks; IntoMask only when >=1 mask active).
    """
    enums = schema["enums"]
    ranges = schema["numeric_ranges"]

    if forced_direction == "IntoMask":
        n_masks = rng.choices([1, 2], weights=[0.50, 0.50], k=1)[0]
    else:
        # Match dataset mask-count distribution: 0 masks (~14%), 1 mask (~43%), 2 masks (~43%)
        n_masks = rng.choices([0, 1, 2], weights=[0.143, 0.432, 0.425], k=1)[0]
    chosen_masks = set(rng.sample(["subject", "canny", "luminance"], k=n_masks))

    use_subject = "subject" in chosen_masks
    use_canny = "canny" in chosen_masks
    use_luminance = "luminance" in chosen_masks

    if forced_direction is not None:
        direction = forced_direction
    else:
        directions = list(enums["direction"])
        if n_masks == 0:
            directions = [d for d in directions if d != "IntoMask"]
        direction = rng.choice(directions)

    if forced_sort_by is not None:
        sort_by = forced_sort_by
    else:
        sort_pool = allowed_sort_by if allowed_sort_by else list(enums["sortBy"])
        sort_by = rng.choice(sort_pool)

    params: dict[str, Any] = {
        "sortBy": sort_by,
        "direction": direction,
    }

    if direction == "ArbitraryAngle":
        ang_min = float(ranges["arbitraryAngle"]["min"])
        ang_max = float(ranges["arbitraryAngle"]["max"])
        params["arbitraryAngle"] = round(rng.uniform(ang_min, ang_max), 2)

    masks: dict[str, Any] = {
        "useSubjectMask": use_subject,
        "useCannyMask": use_canny,
        "useLuminanceMask": use_luminance,
    }
    if n_masks >= 2:
        masks["combinationMode"] = rng.choice(enums["combinationMode"])

    if use_subject:
        s_min = float(ranges["subject.detectionSensitivity"]["min"])
        s_max = float(ranges["subject.detectionSensitivity"]["max"])
        p_min = int(round(float(ranges["subject.padding"]["min"])))
        p_max = int(round(float(ranges["subject.padding"]["max"])))
        masks["subject"] = {
            "detectionSensitivity": round(rng.uniform(s_min, s_max), 2),
            "padding": rng.randint(p_min, p_max),
            # PixelsorterApp only allows mask inversion when a single mask is active.
            "inverted": (n_masks == 1) and (rng.random() < 0.5),
        }

    if use_canny:
        c_min = int(round(float(ranges["canny.thresholdPercent"]["min"])))
        c_max = int(round(float(ranges["canny.thresholdPercent"]["max"])))
        masks["canny"] = {
            "thresholdPercent": rng.randint(c_min, c_max),
        }

    if use_luminance:
        l_min = int(round(float(ranges["luminance.thresholdPercent"]["min"])))
        l_max = int(round(float(ranges["luminance.thresholdPercent"]["max"])))
        masks["luminance"] = {
            "thresholdPercent": rng.randint(l_min, l_max),
            "inverted": (n_masks == 1) and (rng.random() < 0.5),
        }

    params["masks"] = masks
    return params


def _generate_stratified_candidates(
    schema: dict[str, Any],
    rng: random.Random,
    num_candidates: int,
    allowed_sort_by: list[str],
) -> list[dict[str, Any]]:
    """Generate candidates stratified evenly across (sortBy x direction) pairs."""
    directions = list(schema["enums"]["direction"])
    grid = [(sb, d) for sb in allowed_sort_by for d in directions]
    rng.shuffle(grid)

    candidates: list[dict[str, Any]] = []
    for i in range(num_candidates):
        sb, d = grid[i % len(grid)]
        candidates.append(
            sample_random_params(
                schema,
                rng,
                forced_sort_by=sb,
                forced_direction=d,
                allowed_sort_by=allowed_sort_by,
            )
        )
    return candidates


def _perturb_params(
    base_params: dict[str, Any],
    schema: dict[str, Any],
    rng: random.Random,
) -> dict[str, Any]:
    """Create a local numeric perturbation of a promising candidate."""
    ranges = schema["numeric_ranges"]
    p = copy.deepcopy(base_params)

    if p["direction"] == "ArbitraryAngle" and "arbitraryAngle" in p:
        p["arbitraryAngle"] = round((float(p["arbitraryAngle"]) + rng.gauss(0.0, 12.0)) % 360.0, 2)

    masks = p["masks"]
    if masks.get("useSubjectMask") and "subject" in masks:
        s_min = float(ranges["subject.detectionSensitivity"]["min"])
        s_max = float(ranges["subject.detectionSensitivity"]["max"])
        p_min = int(round(float(ranges["subject.padding"]["min"])))
        p_max = int(round(float(ranges["subject.padding"]["max"])))
        subj = masks["subject"]
        subj["detectionSensitivity"] = round(
            min(s_max, max(s_min, float(subj["detectionSensitivity"]) + rng.gauss(0.0, 8.0))), 2
        )
        subj["padding"] = int(
            min(p_max, max(p_min, round(float(subj["padding"]) + rng.gauss(0.0, 8.0))))
        )

    if masks.get("useCannyMask") and "canny" in masks:
        c_min = int(round(float(ranges["canny.thresholdPercent"]["min"])))
        c_max = int(round(float(ranges["canny.thresholdPercent"]["max"])))
        canny = masks["canny"]
        canny["thresholdPercent"] = int(
            min(c_max, max(c_min, round(float(canny["thresholdPercent"]) + rng.gauss(0.0, 8.0))))
        )

    if masks.get("useLuminanceMask") and "luminance" in masks:
        l_min = int(round(float(ranges["luminance.thresholdPercent"]["min"])))
        l_max = int(round(float(ranges["luminance.thresholdPercent"]["max"])))
        lum = masks["luminance"]
        lum["thresholdPercent"] = int(
            min(l_max, max(l_min, round(float(lum["thresholdPercent"]) + rng.gauss(0.0, 8.0))))
        )

    return p


def _score_candidates(
    scr_sess: ort.InferenceSession,
    param_encoder: ParamEncoder,
    img_feat: np.ndarray,
    candidates: list[dict[str, Any]],
) -> np.ndarray:
    param_batch = np.stack([param_encoder.encode(p) for p in candidates], axis=0).astype(np.float32)
    img_batch = np.repeat(img_feat[None, :], len(candidates), axis=0)
    return scr_sess.run(
        ["score"],
        {"image_features": img_batch, "param_features": param_batch},
    )[0][:, 0]


def _select_diverse_top_k(
    candidates: list[dict[str, Any]],
    scores: np.ndarray,
    top_k: int,
    max_per_sort_by: int,
) -> list[int]:
    """
    Select top_k indices while enforcing diversity across sortBy (and avoiding exact
    duplicate (sortBy, direction, mask-combo) tuples when possible).
    """
    order = np.argsort(-scores, kind="mergesort").tolist()
    selected: list[int] = []
    sort_counts: dict[str, int] = {}
    seen_signatures: set[tuple[Any, ...]] = set()

    def _sig(p: dict[str, Any]) -> tuple[Any, ...]:
        m = p["masks"]
        return (
            p["sortBy"],
            p["direction"],
            bool(m.get("useSubjectMask")),
            bool(m.get("useCannyMask")),
            bool(m.get("useLuminanceMask")),
            m.get("combinationMode"),
        )

    # Pass 1: respect both max_per_sort_by and unique structural signatures
    for idx in order:
        if len(selected) >= top_k:
            break
        p = candidates[idx]
        sb = p["sortBy"]
        if sort_counts.get(sb, 0) >= max_per_sort_by:
            continue
        sig = _sig(p)
        if sig in seen_signatures:
            continue
        selected.append(idx)
        sort_counts[sb] = sort_counts.get(sb, 0) + 1
        seen_signatures.add(sig)

    # Pass 2: if top_k > num_sort_by * max_per_sort_by, relax sortBy cap while keeping unique signatures
    if len(selected) < top_k:
        selected_set = set(selected)
        for idx in order:
            if len(selected) >= top_k:
                break
            if idx in selected_set:
                continue
            sig = _sig(candidates[idx])
            if sig in seen_signatures:
                continue
            selected.append(idx)
            selected_set.add(idx)
            seen_signatures.add(sig)

    # Pass 3: fill any remaining slots purely by score
    if len(selected) < top_k:
        selected_set = set(selected)
        for idx in order:
            if len(selected) >= top_k:
                break
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)

    return selected


class ParamPredictor:
    """Reusable ONNX Runtime predictor that keeps encoder and scorer sessions loaded."""

    def __init__(self, artifacts_dir: Path, use_int8: bool = False) -> None:
        schema_path = artifacts_dir / "schema.json"
        encoder_name = "encoder_int8.onnx" if use_int8 else "encoder.onnx"
        encoder_path = artifacts_dir / "onnx" / encoder_name
        scorer_path = artifacts_dir / "onnx" / "scorer.onnx"

        self.schema: dict[str, Any] = json.loads(schema_path.read_text(encoding="utf-8"))
        self.stat_mean = np.array(self.schema["low_level_stats"]["train_mean"], dtype=np.float32)
        self.stat_std = np.array(self.schema["low_level_stats"]["train_std"], dtype=np.float32)
        self.stat_eps = float(self.schema["low_level_stats"]["standardization_eps"])
        self.param_encoder = ParamEncoder(self.schema["enums"])

        self.enc_sess = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
        self.scr_sess = ort.InferenceSession(str(scorer_path), providers=["CPUExecutionProvider"])

    def predict(
        self,
        image_path: Path,
        num_candidates: int = 2000,
        top_k: int = 5,
        seed: int | None = None,
        diverse: bool = True,
        max_per_sort_by: int = 1,
        include_sort_by: list[str] | None = None,
        exclude_sort_by: list[str] | None = None,
        sort_by_penalty: dict[str, float] | None = None,
        refine_per_sort_by: int = 3,
        refine_mutations: int = 16,
    ) -> list[dict[str, Any]]:
        all_sort_by = list(self.schema["enums"]["sortBy"])
        allowed_sort_by = list(include_sort_by) if include_sort_by else list(all_sort_by)
        if exclude_sort_by:
            excl = set(exclude_sort_by)
            allowed_sort_by = [sb for sb in allowed_sort_by if sb not in excl]
        if not allowed_sort_by:
            raise ValueError(f"No valid sortBy modes left after filtering! Available: {all_sort_by}")
        invalid = [sb for sb in allowed_sort_by if sb not in all_sort_by]
        if invalid:
            raise ValueError(f"Unknown sortBy mode(s): {invalid}. Available: {all_sort_by}")
        if sort_by_penalty:
            bad_pen = [sb for sb in sort_by_penalty if sb not in all_sort_by]
            if bad_pen:
                raise ValueError(f"Unknown sortBy mode(s) in penalty: {bad_pen}. Available: {all_sort_by}")

        # 1. Preprocess image & compute low-level statistics
        enc_hwc, stats_hwc, orig_size = load_and_preprocess_image(image_path)
        raw_stats = compute_low_level_stats(stats_hwc, orig_size)
        std_stats = standardize_stats(raw_stats, self.stat_mean, self.stat_std, eps=self.stat_eps)
        img_nchw = np.transpose(enc_hwc, (2, 0, 1))[None, :, :, :].astype(np.float32)

        # 2. Run encoder once
        embedding = self.enc_sess.run(["embedding"], {"image": img_nchw})[0][0]
        img_feat = np.concatenate([embedding, std_stats], axis=0).astype(np.float32)

        # 3. Stage 1: Stratified sampling across sortBy x direction
        rng = random.Random(seed)
        candidates = _generate_stratified_candidates(self.schema, rng, num_candidates, allowed_sort_by)
        scores = _score_candidates(self.scr_sess, self.param_encoder, img_feat, candidates)

        # 4. Stage 2: Local numeric refinement around the best candidates of each sortBy
        if refine_per_sort_by > 0 and refine_mutations > 0:
            refined_candidates: list[dict[str, Any]] = []
            order_s1 = np.argsort(-scores, kind="mergesort")
            per_sb_counts: dict[str, int] = {}
            for idx in order_s1:
                p = candidates[int(idx)]
                sb = p["sortBy"]
                if per_sb_counts.get(sb, 0) >= refine_per_sort_by:
                    continue
                per_sb_counts[sb] = per_sb_counts.get(sb, 0) + 1
                for _ in range(refine_mutations):
                    refined_candidates.append(_perturb_params(p, self.schema, rng))
                if len(per_sb_counts) == len(allowed_sort_by) and all(
                    c >= refine_per_sort_by for c in per_sb_counts.values()
                ):
                    break

            if refined_candidates:
                refined_scores = _score_candidates(
                    self.scr_sess, self.param_encoder, img_feat, refined_candidates
                )
                candidates = candidates + refined_candidates
                scores = np.concatenate([scores, refined_scores], axis=0)

        # 5. Apply optional per-sortBy score penalties (post-refinement so each sortBy is refined fairly)
        if sort_by_penalty:
            penalties = np.array(
                [float(sort_by_penalty.get(c["sortBy"], 0.0)) for c in candidates],
                dtype=np.float32,
            )
            scores = scores - penalties

        # 6. Rank & select top_k (with optional sortBy diversity)
        if diverse:
            chosen_indices = _select_diverse_top_k(
                candidates, scores, min(top_k, len(candidates)), max_per_sort_by=max_per_sort_by
            )
        else:
            chosen_indices = np.argsort(-scores, kind="mergesort")[: min(top_k, len(candidates))].tolist()

        return [
            {
                "rank": rank + 1,
                "score": float(scores[idx]),
                "params": candidates[int(idx)],
            }
            for rank, idx in enumerate(chosen_indices)
        ]


def predict_best_params(
    image_path: Path,
    artifacts_dir: Path,
    num_candidates: int = 2000,
    top_k: int = 5,
    seed: int | None = None,
    diverse: bool = True,
    max_per_sort_by: int = 1,
    include_sort_by: list[str] | None = None,
    exclude_sort_by: list[str] | None = None,
    sort_by_penalty: dict[str, float] | None = None,
    refine_per_sort_by: int = 3,
    refine_mutations: int = 16,
    use_int8: bool = False,
) -> list[dict[str, Any]]:
    """
    Encode the image once via encoder.onnx, run a 2-stage search (stratified sampling
    + local numeric refinement) via scorer.onnx, and return the top_k results.
    """
    predictor = ParamPredictor(artifacts_dir=artifacts_dir, use_int8=use_int8)
    return predictor.predict(
        image_path=image_path,
        num_candidates=num_candidates,
        top_k=top_k,
        seed=seed,
        diverse=diverse,
        max_per_sort_by=max_per_sort_by,
        include_sort_by=include_sort_by,
        exclude_sort_by=exclude_sort_by,
        sort_by_penalty=sort_by_penalty,
        refine_per_sort_by=refine_per_sort_by,
        refine_mutations=refine_mutations,
    )


def _run_worker(args: argparse.Namespace) -> None:
    """Persistent JSONL stdin/stdout worker so callers load ONNX sessions only once."""
    predictor = ParamPredictor(artifacts_dir=args.artifacts_dir, use_int8=args.int8)
    default_include = _parse_csv_list(args.sort_by)
    default_exclude = _parse_csv_list(args.exclude_sort_by)
    default_penalty = _parse_sort_by_penalties(args.sort_by_penalty)
    if default_penalty:
        all_sort_by = list(predictor.schema["enums"]["sortBy"])
        bad_pen = [sb for sb in default_penalty if sb not in all_sort_by]
        if bad_pen:
            raise ValueError(f"Unknown sortBy mode(s) in penalty: {bad_pen}. Available: {all_sort_by}")

    print(json.dumps({"ready": True}), flush=True)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line) if line.startswith("{") else {"image": line}
            image_path = Path(req["image"])
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            results = predictor.predict(
                image_path=image_path,
                num_candidates=int(req.get("candidates", args.candidates)),
                top_k=int(req.get("top_k", args.top_k)),
                seed=req.get("seed", args.seed),
                diverse=bool(req.get("diverse", not args.no_diverse)),
                max_per_sort_by=int(req.get("max_per_sort_by", args.max_per_sort_by)),
                include_sort_by=req.get("include_sort_by", default_include),
                exclude_sort_by=req.get("exclude_sort_by", default_exclude),
                sort_by_penalty=req.get("sort_by_penalty", default_penalty),
            )
            print(json.dumps({"ok": True, "results": results}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)


def _format_summary(params: dict[str, Any]) -> str:
    direction = params["direction"]
    if direction == "ArbitraryAngle":
        direction = f"ArbitraryAngle({params['arbitraryAngle']}°)"
    masks = params["masks"]
    active = []
    if masks.get("useSubjectMask"):
        s = masks["subject"]
        inv = ", inv" if s.get("inverted") else ""
        active.append(f"Subject(sens={s['detectionSensitivity']}, pad={s['padding']}{inv})")
    if masks.get("useCannyMask"):
        active.append(f"Canny(thr={masks['canny']['thresholdPercent']})")
    if masks.get("useLuminanceMask"):
        l = masks["luminance"]
        inv = ", inv" if l.get("inverted") else ""
        active.append(f"Lum(thr={l['thresholdPercent']}{inv})")
    if active:
        combo = f" [{masks['combinationMode']}]" if len(active) > 1 else ""
        mask_str = " + ".join(active) + combo
    else:
        mask_str = "NoMask"
    return f"{params['sortBy']} | {direction} | {mask_str}"


def _parse_csv_list(raw: list[str] | None) -> list[str] | None:
    if not raw:
        return None
    out: list[str] = []
    for item in raw:
        for part in item.split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out or None


def _parse_sort_by_penalties(raw: list[str] | None) -> dict[str, float] | None:
    """Parse specs like ['Lightness=0.55', 'Warmth=0.1'] into {'Lightness': 0.55, 'Warmth': 0.1}."""
    items = _parse_csv_list(raw)
    if not items:
        return None
    out: dict[str, float] = {}
    for entry in items:
        if entry.lower() == "none":
            continue
        if "=" not in entry:
            raise ValueError(
                f"Invalid --sort-by-penalty entry '{entry}'. Expected MODE=VALUE (e.g. Lightness=0.55)."
            )
        mode, val_str = entry.split("=", 1)
        mode = mode.strip()
        val = float(val_str.strip())
        if val != 0.0:
            out[mode] = val
    return out or None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Suggest top Pixelsorter parameters for an input image using ONNX models."
    )
    parser.add_argument("image", nargs="?", type=Path, help="Path to input image (omit with --worker)")
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Run as a persistent JSONL stdin/stdout worker (loads ONNX models once)",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Use encoder_int8.onnx instead of FP32 encoder.onnx for faster CPU inference",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=2000,
        help="Number of stratified Stage-1 candidate parameter sets to score (default: 2000)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top parameter suggestions to output (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible candidate sampling",
    )
    parser.add_argument(
        "--no-diverse",
        action="store_true",
        help="Disable sortBy diversity and return raw top-k by score",
    )
    parser.add_argument(
        "--max-per-sort-by",
        type=int,
        default=1,
        help="Maximum suggestions per sortBy when diversity is enabled (default: 1)",
    )
    parser.add_argument(
        "--sort-by",
        action="append",
        default=None,
        help="Restrict search to specific sortBy mode(s), comma-separated or repeatable",
    )
    parser.add_argument(
        "--exclude-sort-by",
        action="append",
        default=None,
        help="Exclude specific sortBy mode(s), e.g. --exclude-sort-by Lightness",
    )
    parser.add_argument(
        "--sort-by-penalty",
        action="append",
        default=None,
        help="Subtract a score penalty from specific sortBy mode(s), e.g. --sort-by-penalty Lightness=0.55",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output only machine-readable JSON (if --top-k 1, outputs the single best params object)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
        help="Path to artifacts directory (default: ./artifacts)",
    )
    args = parser.parse_args()

    if args.worker:
        _run_worker(args)
        return

    if args.image is None:
        parser.error("the following arguments are required: image (unless --worker is set)")
    if not args.image.exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    penalties = _parse_sort_by_penalties(args.sort_by_penalty)
    results = predict_best_params(
        image_path=args.image,
        artifacts_dir=args.artifacts_dir,
        num_candidates=args.candidates,
        top_k=args.top_k,
        seed=args.seed,
        diverse=not args.no_diverse,
        max_per_sort_by=args.max_per_sort_by,
        include_sort_by=_parse_csv_list(args.sort_by),
        exclude_sort_by=_parse_csv_list(args.exclude_sort_by),
        sort_by_penalty=penalties,
        use_int8=args.int8,
    )

    if args.json:
        out = results[0]["params"] if args.top_k == 1 else results
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    mode_str = f"divers (max {args.max_per_sort_by}/sortBy)" if not args.no_diverse else "raw top-k"
    pen_str = (
        f", Penalty: {', '.join(f'{k}-{v:g}' for k, v in penalties.items())}" if penalties else ""
    )
    print(f"Bild: {args.image} ({args.candidates} stratifizierte Kandidaten + lokale Verfeinerung, {mode_str}{pen_str})\n")
    for item in results:
        print(f"#{item['rank']}  Score: {item['score']:+.4f}  ->  {_format_summary(item['params'])}")
    print("\nBester Parameter-Satz (JSON):")
    print(json.dumps(results[0]["params"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
