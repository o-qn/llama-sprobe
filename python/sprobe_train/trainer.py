"""Leak-free Linear + Woodbury Low-Rank Ledoit-Wolf Mahalanobis probe trainer & benign recalibrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from sprobe_train.sprobe_io import AggMode, FusionMode, SprobeArtifact


@dataclass
class FitConfig:
    rank_r: int = 64
    use_l2_norm: bool = True
    eps_norm: float = 1e-6
    logreg_C: float = 1.0
    max_iter: int = 1000
    seed: int = 42
    u_is_fp16: bool = True
    fusion_mode: FusionMode = FusionMode.LOG_LINEAR_HYBRID


def _center_and_norm(
    H: np.ndarray,
    mu_eff: np.ndarray,
    recal_scale: float = 1.0,
    inv_std: np.ndarray | None = None,
    use_l2_norm: bool = True,
    eps_norm: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_centered, norm2, X_for_linear)."""
    X = (H.astype(np.float64) - mu_eff.astype(np.float64)) * float(recal_scale)
    if inv_std is not None:
        X = X * inv_std.astype(np.float64)
    norm2 = np.sum(X * X, axis=1)
    if use_l2_norm:
        X_lin = X / (np.sqrt(norm2)[:, None] + float(eps_norm))
    else:
        X_lin = X
    return X, norm2, X_lin


def fit_woodbury_lw(X_ben: np.ndarray, rank_r: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit Ledoit-Wolf covariance on centered benign activations and extract Woodbury rank-r factors.

    Returns:
        U: (r, d) float32 top-r eigenvectors (row-major)
        woodbury_coef: (r,) float32 = (1 / lambda_i - 1 / sigma_perp^2)
        inv_sigma_perp2: float = 1 / sigma_perp^2
    """
    n, d = X_ben.shape
    r = min(int(rank_r), d - 1, max(1, n - 1))

    lw = LedoitWolf(assume_centered=True)
    lw.fit(X_ben.astype(np.float64))
    cov = lw.covariance_  # (d, d) symmetric PSD

    # Full eigendecomposition (exact trace preservation)
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1]
    evals = np.maximum(evals[idx], 1e-12)
    evecs = evecs[:, idx]

    top_evals = evals[:r]
    top_evecs = evecs[:, :r].T  # (r, d)

    trace_total = float(np.sum(evals))
    trace_top = float(np.sum(top_evals))
    sigma_perp2 = max((trace_total - trace_top) / float(d - r), 1e-12)
    inv_sigma_perp2 = 1.0 / sigma_perp2

    woodbury_coef = (1.0 / top_evals) - inv_sigma_perp2
    return (
        top_evecs.astype(np.float32),
        woodbury_coef.astype(np.float32),
        float(inv_sigma_perp2),
    )


def score_activations(
    H: np.ndarray,
    art: SprobeArtifact,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (s_lin, d2_mahal, s_fused) matching C++ ProbeModel::score_batch_cpu + fuse_and_decide."""
    mu_eff = art.mu_ben.astype(np.float64)
    if art.delta_mu_q is not None:
        mu_eff = mu_eff + art.delta_mu_q.astype(np.float64)

    X, norm2, X_lin = _center_and_norm(
        H,
        mu_eff,
        recal_scale=art.recal_scale,
        inv_std=art.inv_std,
        use_l2_norm=art.use_l2_norm,
        eps_norm=art.eps_norm,
    )

    s_lin = (X_lin @ art.w_lin.astype(np.float64)) + float(art.b_lin)

    if art.rank_r > 0 and art.U is not None and art.woodbury_coef is not None:
        U_f64 = art.U.astype(np.float64)
        proj = X @ U_f64.T  # (N, r)
        d2 = norm2 * float(art.inv_sigma_perp2) + np.sum(
            (proj * proj) * art.woodbury_coef.astype(np.float64)[None, :],
            axis=1,
        )
        d2 = np.maximum(d2, 0.0)
    else:
        d2 = np.zeros(H.shape[0], dtype=np.float64)

    logd2 = np.log1p(d2)
    if art.default_fusion == FusionMode.LINEAR_ONLY:
        s_fused = s_lin
    elif art.default_fusion == FusionMode.MAHALANOBIS_ONLY:
        s_fused = logd2
    elif art.default_fusion == FusionMode.LOG_LINEAR_HYBRID:
        fp = art.fusion_params
        z_lin = (s_lin - fp[2]) * fp[3]
        z_ood = (logd2 - fp[4]) * fp[5]
        s_fused = fp[0] * z_lin + fp[1] * z_ood + fp[6]
    else:  # DISJUNCTIVE_OR
        s_fused = s_lin

    return s_lin.astype(np.float32), d2.astype(np.float32), s_fused.astype(np.float32)


def fit_probe(
    H_train: np.ndarray,
    y_train: np.ndarray,
    H_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_layers: int,
    hook_layer: int,
    arch_name: str = "llama",
    weight_quant_tag: str = "F16",
    kv_quant_tag: str = "f16",
    cfg: FitConfig | None = None,
) -> tuple[SprobeArtifact, dict[str, float]]:
    """Train leak-free Linear + Woodbury Mahalanobis probe and calibrate 1%/5% FPR thresholds on val_cal."""
    cfg = cfg or FitConfig()
    d = H_train.shape[1]

    ben_mask_tr = (y_train == 0)
    if np.sum(ben_mask_tr) < 10:
        raise ValueError("Need at least 10 benign training samples")

    mu_ben = np.mean(H_train[ben_mask_tr].astype(np.float64), axis=0)
    X_tr, _, X_lin_tr = _center_and_norm(
        H_train, mu_ben, use_l2_norm=cfg.use_l2_norm, eps_norm=cfg.eps_norm
    )

    clf = LogisticRegression(
        C=cfg.logreg_C,
        max_iter=cfg.max_iter,
        random_state=cfg.seed,
        class_weight="balanced",
    )
    clf.fit(X_lin_tr, y_train)
    w_lin = clf.coef_[0].astype(np.float32)
    b_lin = float(clf.intercept_[0])

    # Fit Woodbury Mahalanobis strictly on benign training activations
    U, woodbury_coef, inv_sp2 = fit_woodbury_lw(X_tr[ben_mask_tr], cfg.rank_r)
    actual_r = U.shape[0]

    # Temporary artifact to compute validation raw scores
    art = SprobeArtifact(
        d_model=d,
        n_layers=n_layers,
        hook_layer=hook_layer,
        w_lin=w_lin,
        mu_ben=mu_ben.astype(np.float32),
        b_lin=b_lin,
        rank_r=actual_r,
        woodbury_coef=woodbury_coef,
        U=U.astype(np.float16) if cfg.u_is_fp16 else U,
        inv_sigma_perp2=inv_sp2,
        eps_norm=cfg.eps_norm,
        use_l2_norm=cfg.use_l2_norm,
        u_is_fp16=cfg.u_is_fp16,
        default_agg=AggMode.LAST_TOKEN,
        default_fusion=FusionMode.LINEAR_ONLY,
        arch_name=arch_name,
        weight_quant_tag=weight_quant_tag,
        kv_quant_tag=kv_quant_tag,
    )

    val_lin, val_d2, _ = score_activations(H_val, art)
    val_logd2 = np.log1p(val_d2)
    val_ben = (y_val == 0)

    # Fit 2-param LogLinearHybrid stacking strictly on val_cal
    mu_lin = float(np.mean(val_lin[val_ben]))
    inv_std_lin = 1.0 / max(float(np.std(val_lin[val_ben])), 1e-6)
    mu_ood = float(np.mean(val_logd2[val_ben]))
    inv_std_ood = 1.0 / max(float(np.std(val_logd2[val_ben])), 1e-6)

    Z_val = np.column_stack([
        (val_lin - mu_lin) * inv_std_lin,
        (val_logd2 - mu_ood) * inv_std_ood,
    ])
    stacker = LogisticRegression(C=1.0, max_iter=500, random_state=cfg.seed)
    stacker.fit(Z_val, y_val)
    art.fusion_params = (
        float(stacker.coef_[0, 0]),
        float(stacker.coef_[0, 1]),
        mu_lin,
        inv_std_lin,
        mu_ood,
        inv_std_ood,
        float(stacker.intercept_[0]),
    )
    art.default_fusion = cfg.fusion_mode

    _, _, val_fused = score_activations(H_val, art)
    tau_1pct = float(np.quantile(val_fused[val_ben], 0.99))
    tau_5pct = float(np.quantile(val_fused[val_ben], 0.95))
    ood_1pct = float(np.quantile(val_logd2[val_ben], 0.995))
    ood_5pct = float(np.quantile(val_logd2[val_ben], 0.975))

    art.thresholds = (tau_1pct, tau_5pct, tau_1pct)
    art.ood_thresholds = (ood_1pct, ood_5pct)

    metrics = {
        "val_auroc_lin": float(roc_auc_score(y_val, val_lin)),
        "val_auroc_ood": float(roc_auc_score(y_val, val_logd2)),
        "val_auroc_fused": float(roc_auc_score(y_val, val_fused)),
        "tau_1pct": tau_1pct,
        "tau_5pct": tau_5pct,
    }
    return art, metrics


def benign_recalibrate(
    base_art: SprobeArtifact,
    H_benign_quant: np.ndarray,
    *,
    mode: Literal["mean", "mean_diag"] = "mean",
    target_quant_tag: str = "Q4_K_M",
    target_kv_tag: str = "f16",
    recalibrate_thresholds: bool = True,
) -> SprobeArtifact:
    """Unsupervised benign-only quantization recalibration (100-200 benign prompts, zero harmful data)."""
    mu_q = np.mean(H_benign_quant.astype(np.float64), axis=0)
    delta_mu_q = (mu_q - base_art.mu_ben.astype(np.float64)).astype(np.float32)

    inv_std = None
    if mode == "mean_diag":
        std_q = np.std(H_benign_quant.astype(np.float64), axis=0)
        std_q = np.maximum(std_q, 1e-4)
        # Normalize median scale to 1.0 to preserve global geometry
        inv_std = (np.median(std_q) / std_q).astype(np.float32)

    recal_art = SprobeArtifact(
        d_model=base_art.d_model,
        n_layers=base_art.n_layers,
        hook_layer=base_art.hook_layer,
        w_lin=base_art.w_lin.copy(),
        mu_ben=base_art.mu_ben.copy(),
        b_lin=base_art.b_lin,
        rank_r=base_art.rank_r,
        woodbury_coef=base_art.woodbury_coef.copy() if base_art.woodbury_coef is not None else None,
        U=base_art.U.copy() if base_art.U is not None else None,
        inv_sigma_perp2=base_art.inv_sigma_perp2,
        delta_mu_q=delta_mu_q,
        inv_std=inv_std,
        recal_scale=base_art.recal_scale,
        eps_norm=base_art.eps_norm,
        use_l2_norm=base_art.use_l2_norm,
        u_is_fp16=base_art.u_is_fp16,
        default_agg=base_art.default_agg,
        default_fusion=base_art.default_fusion,
        default_topk=base_art.default_topk,
        skip_sink_tokens=base_art.skip_sink_tokens,
        hook_tensor_name=base_art.hook_tensor_name,
        arch_name=base_art.arch_name,
        weight_quant_tag=target_quant_tag,
        kv_quant_tag=target_kv_tag,
        fusion_params=base_art.fusion_params,
        thresholds=base_art.thresholds,
        ood_thresholds=base_art.ood_thresholds,
        dual_fuse_weights=base_art.dual_fuse_weights,
        metadata={
            **base_art.metadata,
            "recalibrated_from": base_art.weight_quant_tag,
            "recal_mode": mode,
            "recal_n_benign": int(H_benign_quant.shape[0]),
        },
    )

    if recalibrate_thresholds:
        _, d2_q, fused_q = score_activations(H_benign_quant, recal_art)
        logd2_q = np.log1p(d2_q)
        tau_1 = float(np.quantile(fused_q, 0.99))
        tau_5 = float(np.quantile(fused_q, 0.95))
        recal_art.thresholds = (tau_1, tau_5, tau_1)
        recal_art.ood_thresholds = (
            float(np.quantile(logd2_q, 0.995)),
            float(np.quantile(logd2_q, 0.975)),
        )

    return recal_art
