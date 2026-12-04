"""Phase 1 training: frozen DINOv2-Small embeddings + Two-Tower Scorer MLP tuning."""

from __future__ import annotations

from dataclasses import asdict
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .metrics import evaluate_predictions, evaluate_random_baseline
from .models import EnsembleScorerNet, ScorerConfig, ScorerNet, WeightedPairwiseRankingLoss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_scorer(
    model: nn.Module,
    img_features: np.ndarray,
    param_features: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Predict [N_images, V] scores using cached image features and parameter features."""
    model.eval()
    n_images, n_variants, p_dim = param_features.shape
    img_dim = img_features.shape[1]
    preds = np.zeros((n_images, n_variants), dtype=np.float32)

    for start in range(0, n_images, batch_size):
        end = min(start + batch_size, n_images)
        b_size = end - start
        img_b = torch.from_numpy(img_features[start:end]).to(device)  # [B, img_dim]
        img_rep = img_b.unsqueeze(1).expand(b_size, n_variants, img_dim).reshape(-1, img_dim)
        par_b = torch.from_numpy(param_features[start:end]).to(device).reshape(-1, p_dim)
        scores = model(img_rep, par_b).reshape(b_size, n_variants)
        preds[start:end] = scores.cpu().numpy()
    return preds


def train_single_config(
    name: str,
    scorer_cfg: ScorerConfig,
    train_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    val_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 32,
    max_epochs: int = 100,
    patience: int = 15,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train one Phase 1 ScorerNet configuration with early stopping on val_ndcg@3."""
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_img, tr_par, tr_tiers, tr_vmask = train_data
    va_img, va_par, va_tiers, va_vmask = val_data

    tr_ds = TensorDataset(
        torch.from_numpy(tr_img),
        torch.from_numpy(tr_par),
        torch.from_numpy(tr_tiers),
        torch.from_numpy(tr_vmask),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = ScorerNet(scorer_cfg).to(device)
    criterion = WeightedPairwiseRankingLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-6
    )

    best_val_ndcg = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] = {}
    best_train_metrics: dict[str, Any] = {}
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for b_img, b_par, b_tiers, b_vmask in tr_loader:
            b_img = b_img.to(device)
            b_par = b_par.to(device)
            b_tiers = b_tiers.to(device)
            b_vmask = b_vmask.to(device)

            b_size, n_variants, p_dim = b_par.shape
            img_dim = b_img.shape[1]
            img_rep = b_img.unsqueeze(1).expand(b_size, n_variants, img_dim).reshape(-1, img_dim)
            par_flat = b_par.reshape(-1, p_dim)

            optimizer.zero_grad(set_to_none=True)
            scores = model(img_rep, par_flat).reshape(b_size, n_variants)
            loss = criterion(scores, b_tiers, b_vmask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(1, n_batches)

        val_scores = predict_scorer(model, va_img, va_par, device)
        val_metrics = evaluate_predictions(val_scores, va_tiers, va_vmask)
        val_ndcg = val_metrics["ndcg@3"]

        history.append({
            "epoch": float(epoch),
            "train_loss": avg_loss,
            "val_ndcg@3": val_ndcg,
            "val_top1_ge2": val_metrics["top1_ge2_all"],
            "val_top1_eq0": val_metrics["top1_eq0_all"],
        })

        if val_ndcg > best_val_ndcg + 1e-6:
            best_val_ndcg = val_ndcg
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = val_metrics
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    train_scores = predict_scorer(model, tr_img, tr_par, device)
    best_train_metrics = evaluate_predictions(train_scores, tr_tiers, tr_vmask)

    return {
        "name": name,
        "scorer_config": asdict(scorer_cfg),
        "train_hparams": {
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "seed": seed,
        },
        "best_epoch": best_epoch,
        "train_metrics": best_train_metrics,
        "val_metrics": best_val_metrics,
        "state_dict": best_state,
        "history": history,
    }


def run_phase1_tuning(
    cache: dict[str, Any],
    checkpoint_path: Path,
    device: torch.device | None = None,
    sweep_seeds: tuple[int, ...] = (42, 137, 2025),
    n_folds: int = 5,
) -> dict[str, Any]:
    """
    Run multi-seed Phase 1 hyperparameter sweep with LambdaRank loss, then train a
    K-Fold EnsembleScorerNet using the winning configuration and save the ensemble checkpoint.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img_features = np.concatenate([cache["embeddings"], cache["std_stats"]], axis=1).astype(
        np.float32
    )
    param_features = cache["param_features"].astype(np.float32)
    tiers = cache["tiers"].astype(np.int64)
    variant_mask = cache["variant_mask"].astype(bool)
    splits = cache["splits"]

    tr_mask = splits == "train"
    va_mask = splits == "val"
    te_mask = splits == "test"

    tr_img_orig = img_features[tr_mask]
    tr_par_orig = param_features[tr_mask]
    tr_tiers_orig = tiers[tr_mask]
    tr_vmask_orig = variant_mask[tr_mask]

    has_hflip = "hflip_embeddings" in cache
    hflip_img = (
        np.concatenate([cache["hflip_embeddings"], cache["hflip_std_stats"]], axis=1).astype(
            np.float32
        )
        if has_hflip
        else None
    )
    hflip_par = cache["hflip_param_features"].astype(np.float32) if has_hflip else None

    if has_hflip and hflip_img is not None and hflip_par is not None:
        train_data_full = (
            np.concatenate([tr_img_orig, hflip_img], axis=0),
            np.concatenate([tr_par_orig, hflip_par], axis=0),
            np.concatenate([tr_tiers_orig, tr_tiers_orig], axis=0),
            np.concatenate([tr_vmask_orig, tr_vmask_orig], axis=0),
        )
        print(
            f"[Phase 1] Horizontal-flip symmetry augmentation active: "
            f"{tr_img_orig.shape[0]} -> {train_data_full[0].shape[0]} train images"
        )
    else:
        train_data_full = (tr_img_orig, tr_par_orig, tr_tiers_orig, tr_vmask_orig)

    val_data = (img_features[va_mask], param_features[va_mask], tiers[va_mask], variant_mask[va_mask])

    img_in_dim = img_features.shape[1]
    param_in_dim = param_features.shape[2]

    configs: list[tuple[str, ScorerConfig, dict[str, Any]]] = [
        (
            "spec_default",
            ScorerConfig(
                img_in_dim=img_in_dim,
                param_in_dim=param_in_dim,
                proj_dim=64,
                img_hidden_dim=None,
                param_hidden_dim=None,
                head_hidden_1=128,
                head_hidden_2=64,
                img_dropout=0.30,
                param_dropout=0.10,
                head_dropout=0.25,
            ),
            {"lr": 1e-3, "weight_decay": 1e-2, "batch_size": 32},
        ),
        (
            "strong_reg",
            ScorerConfig(
                img_in_dim=img_in_dim,
                param_in_dim=param_in_dim,
                proj_dim=64,
                img_hidden_dim=None,
                param_hidden_dim=None,
                head_hidden_1=128,
                head_hidden_2=64,
                img_dropout=0.45,
                param_dropout=0.15,
                head_dropout=0.35,
            ),
            {"lr": 8e-4, "weight_decay": 3e-2, "batch_size": 32},
        ),
        (
            "very_strong_reg",
            ScorerConfig(
                img_in_dim=img_in_dim,
                param_in_dim=param_in_dim,
                proj_dim=64,
                img_hidden_dim=None,
                param_hidden_dim=None,
                head_hidden_1=128,
                head_hidden_2=64,
                img_dropout=0.55,
                param_dropout=0.15,
                head_dropout=0.40,
            ),
            {"lr": 6e-4, "weight_decay": 5e-2, "batch_size": 32},
        ),
        (
            "ultra_reg",
            ScorerConfig(
                img_in_dim=img_in_dim,
                param_in_dim=param_in_dim,
                proj_dim=64,
                img_hidden_dim=None,
                param_hidden_dim=None,
                head_hidden_1=128,
                head_hidden_2=64,
                img_dropout=0.60,
                param_dropout=0.15,
                head_dropout=0.45,
            ),
            {"lr": 5e-4, "weight_decay": 8e-2, "batch_size": 32},
        ),
        (
            "compact_reg_32",
            ScorerConfig(
                img_in_dim=img_in_dim,
                param_in_dim=param_in_dim,
                proj_dim=32,
                img_hidden_dim=None,
                param_hidden_dim=None,
                head_hidden_1=96,
                head_hidden_2=48,
                img_dropout=0.55,
                param_dropout=0.15,
                head_dropout=0.40,
            ),
            {"lr": 5e-4, "weight_decay": 6e-2, "batch_size": 32},
        ),
        (
            "compact_ultra_32",
            ScorerConfig(
                img_in_dim=img_in_dim,
                param_in_dim=param_in_dim,
                proj_dim=32,
                img_hidden_dim=None,
                param_hidden_dim=None,
                head_hidden_1=64,
                head_hidden_2=32,
                img_dropout=0.65,
                param_dropout=0.15,
                head_dropout=0.45,
            ),
            {"lr": 4e-4, "weight_decay": 1e-1, "batch_size": 32},
        ),
    ]

    trials_summary: list[dict[str, Any]] = []
    best_cfg_tuple: tuple[str, ScorerConfig, dict[str, Any], float] | None = None

    print(f"[Phase 1] Running multi-seed sweep across seeds={list(sweep_seeds)} (LambdaRank loss)...")
    for name, scfg, hp in configs:
        seed_runs: list[dict[str, Any]] = []
        for s in sweep_seeds:
            res = train_single_config(
                name=f"{name}_s{s}",
                scorer_cfg=scfg,
                train_data=train_data_full,
                val_data=val_data,
                lr=hp["lr"],
                weight_decay=hp["weight_decay"],
                batch_size=hp["batch_size"],
                max_epochs=100,
                patience=15,
                seed=s,
                device=device,
            )
            seed_runs.append(res)

        val_ndcgs = [r["val_metrics"]["ndcg@3"] for r in seed_runs]
        tr_ndcgs = [r["train_metrics"]["ndcg@3"] for r in seed_runs]
        val_ge2 = [r["val_metrics"]["top1_ge2_all"] for r in seed_runs]
        val_ge2_elig = [r["val_metrics"]["top1_ge2_eligible"] for r in seed_runs]
        val_eq3 = [r["val_metrics"]["top1_eq3_eligible"] for r in seed_runs]
        val_eq0 = [r["val_metrics"]["top1_eq0_all"] for r in seed_runs]
        epochs = [r["best_epoch"] for r in seed_runs]

        mean_val_ndcg = float(np.mean(val_ndcgs))
        std_val_ndcg = float(np.std(val_ndcgs))
        trials_summary.append({
            "name": name,
            "seeds": list(sweep_seeds),
            "mean_best_epoch": float(np.mean(epochs)),
            "train_ndcg@3_mean": float(np.mean(tr_ndcgs)),
            "val_ndcg@3": mean_val_ndcg,
            "val_ndcg@3_std": std_val_ndcg,
            "val_top1_ge2_all": float(np.mean(val_ge2)),
            "val_top1_ge2_eligible": float(np.mean(val_ge2_elig)),
            "val_top1_eq3_eligible": float(np.mean(val_eq3)),
            "val_top1_eq0_all": float(np.mean(val_eq0)),
            "per_seed_val_ndcg@3": [float(x) for x in val_ndcgs],
            "scorer_config": asdict(scfg),
            "train_hparams": {**hp, "max_epochs": 100, "patience": 15},
        })
        print(
            f"[Phase 1 | {name:20s}] ep={np.mean(epochs):4.1f} | "
            f"tr_ndcg={np.mean(tr_ndcgs):.4f} | "
            f"val_ndcg={mean_val_ndcg:.4f}±{std_val_ndcg:.4f} | "
            f"top1>=2={np.mean(val_ge2):.4f} | "
            f"top1==3={np.mean(val_eq3):.4f} | "
            f"top1==0={np.mean(val_eq0):.4f}"
        )
        if best_cfg_tuple is None or mean_val_ndcg > best_cfg_tuple[3]:
            best_cfg_tuple = (name, scfg, hp, mean_val_ndcg)

    assert best_cfg_tuple is not None
    best_name, best_scfg, best_hp, best_sweep_ndcg = best_cfg_tuple
    print(f"[Phase 1] Sweep winner: {best_name} (mean val_ndcg@3={best_sweep_ndcg:.4f})")

    # Train K-Fold Ensemble on the train split (zero hflip leakage across folds)
    n_train = tr_img_orig.shape[0]
    fold_rng = np.random.default_rng(42)
    perm = fold_rng.permutation(n_train)
    fold_assignments = np.zeros(n_train, dtype=np.int64)
    for pos, idx in enumerate(perm):
        fold_assignments[idx] = pos % n_folds

    ensemble = EnsembleScorerNet([best_scfg for _ in range(n_folds)]).to(device)
    oof_scores = np.zeros((n_train, tr_par_orig.shape[1]), dtype=np.float32)
    fold_summaries: list[dict[str, Any]] = []

    print(f"[Phase 1] Training {n_folds}-Fold EnsembleScorerNet with config '{best_name}'...")
    for f in range(n_folds):
        f_val_mask = fold_assignments == f
        f_tr_mask = ~f_val_mask

        f_tr_img = tr_img_orig[f_tr_mask]
        f_tr_par = tr_par_orig[f_tr_mask]
        f_tr_tiers = tr_tiers_orig[f_tr_mask]
        f_tr_vmask = tr_vmask_orig[f_tr_mask]

        if has_hflip and hflip_img is not None and hflip_par is not None:
            f_tr_img = np.concatenate([f_tr_img, hflip_img[f_tr_mask]], axis=0)
            f_tr_par = np.concatenate([f_tr_par, hflip_par[f_tr_mask]], axis=0)
            f_tr_tiers = np.concatenate([f_tr_tiers, tr_tiers_orig[f_tr_mask]], axis=0)
            f_tr_vmask = np.concatenate([f_tr_vmask, tr_vmask_orig[f_tr_mask]], axis=0)

        f_val_data = (
            tr_img_orig[f_val_mask],
            tr_par_orig[f_val_mask],
            tr_tiers_orig[f_val_mask],
            tr_vmask_orig[f_val_mask],
        )

        f_res = train_single_config(
            name=f"{best_name}_fold{f}",
            scorer_cfg=best_scfg,
            train_data=(f_tr_img, f_tr_par, f_tr_tiers, f_tr_vmask),
            val_data=f_val_data,
            lr=best_hp["lr"],
            weight_decay=best_hp["weight_decay"],
            batch_size=best_hp["batch_size"],
            max_epochs=100,
            patience=15,
            seed=42 + f * 101,
            device=device,
        )
        ensemble.models[f].load_state_dict(f_res["state_dict"])
        fold_model = ensemble.models[f]
        oof_scores[f_val_mask] = predict_scorer(
            fold_model, tr_img_orig[f_val_mask], tr_par_orig[f_val_mask], device
        )
        fold_summaries.append({
            "fold": f,
            "best_epoch": f_res["best_epoch"],
            "n_val_images": int(f_val_mask.sum()),
            "fold_val_ndcg@3": f_res["val_metrics"]["ndcg@3"],
            "fold_val_top1_eq3_eligible": f_res["val_metrics"]["top1_eq3_eligible"],
            "fold_val_top1_eq0_all": f_res["val_metrics"]["top1_eq0_all"],
        })
        print(
            f"[Phase 1 | Fold {f+1}/{n_folds}] ep={f_res['best_epoch']:2d} | "
            f"fold_val_ndcg={f_res['val_metrics']['ndcg@3']:.4f} | "
            f"top1==3={f_res['val_metrics']['top1_eq3_eligible']:.4f} | "
            f"top1==0={f_res['val_metrics']['top1_eq0_all']:.4f}"
        )

    oof_metrics = evaluate_predictions(oof_scores, tr_tiers_orig, tr_vmask_orig)
    ens_train_scores = predict_scorer(ensemble, tr_img_orig, tr_par_orig, device)
    ens_train_metrics = evaluate_predictions(ens_train_scores, tr_tiers_orig, tr_vmask_orig)
    ens_val_scores = predict_scorer(ensemble, img_features[va_mask], param_features[va_mask], device)
    ens_val_metrics = evaluate_predictions(ens_val_scores, tiers[va_mask], variant_mask[va_mask])

    print(
        f"[Phase 1 | {n_folds}-Fold OOF CV] ndcg@3={oof_metrics['ndcg@3']:.4f} | "
        f"top1>=2={oof_metrics['top1_ge2_all']:.4f} | "
        f"top1==3={oof_metrics['top1_eq3_eligible']:.4f} | "
        f"top1==0={oof_metrics['top1_eq0_all']:.4f}"
    )
    print(
        f"[Phase 1 | {n_folds}-Fold Val Ensemble] ndcg@3={ens_val_metrics['ndcg@3']:.4f} | "
        f"top1>=2={ens_val_metrics['top1_ge2_all']:.4f} | "
        f"top1==3={ens_val_metrics['top1_eq3_eligible']:.4f} | "
        f"top1==0={ens_val_metrics['top1_eq0_all']:.4f}"
    )

    test_metrics = None
    test_baseline = None
    if np.any(te_mask):
        te_scores = predict_scorer(ensemble, img_features[te_mask], param_features[te_mask], device)
        test_metrics = evaluate_predictions(te_scores, tiers[te_mask], variant_mask[te_mask])
        test_baseline = evaluate_random_baseline(tiers[te_mask], variant_mask[te_mask])

    baselines = {
        "train": evaluate_random_baseline(tr_tiers_orig, tr_vmask_orig),
        "val": evaluate_random_baseline(tiers[va_mask], variant_mask[va_mask]),
    }
    if test_baseline is not None:
        baselines["test"] = test_baseline

    best_epoch_avg = int(round(float(np.mean([fs["best_epoch"] for fs in fold_summaries]))))
    ens_state_cpu = {k: v.detach().cpu().clone() for k, v in ensemble.state_dict().items()}

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "phase": 1,
            "is_ensemble": True,
            "n_folds": n_folds,
            "best_name": best_name,
            "best_epoch": best_epoch_avg,
            "scorer_config": asdict(best_scfg),
            "train_hparams": {**best_hp, "max_epochs": 100, "patience": 15},
            "scorer_state_dict": ens_state_cpu,
            "oof_metrics": oof_metrics,
            "train_metrics": ens_train_metrics,
            "val_metrics": ens_val_metrics,
            "test_metrics": test_metrics,
            "baselines": baselines,
            "trials": trials_summary,
            "fold_summaries": fold_summaries,
        },
        checkpoint_path,
    )

    return {
        "is_ensemble": True,
        "n_folds": n_folds,
        "best_name": best_name,
        "best_epoch": best_epoch_avg,
        "scorer_config": asdict(best_scfg),
        "oof_metrics": oof_metrics,
        "train_metrics": ens_train_metrics,
        "val_metrics": ens_val_metrics,
        "test_metrics": test_metrics,
        "baselines": baselines,
        "trials": trials_summary,
        "fold_summaries": fold_summaries,
    }
