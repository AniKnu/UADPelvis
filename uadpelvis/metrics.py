"""Pixel-level evaluation metrics."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def confusion_at(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> Dict[str, int]:
    pred = y_score >= thr
    y_true = y_true.astype(bool)
    return dict(tp=int(np.sum(pred & y_true)), fp=int(np.sum(pred & ~y_true)),
                fn=int(np.sum(~pred & y_true)), tn=int(np.sum(~pred & ~y_true)))


def rates(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    def div(a, b):
        return a / b if b else float("nan")
    return dict(
        accuracy=div(tp + tn, tp + fp + fn + tn),
        precision=div(tp, tp + fp),
        sensitivity=div(tp, tp + fn),
        specificity=div(tn, tn + fp),
        fpr=div(fp, fp + tn),
        dice=div(2 * tp, 2 * tp + fp + fn),
    )


def metrics_at(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> Dict[str, float]:
    c = confusion_at(y_true, y_score, thr)
    return {**c, **rates(**c)}


def roc_youden(y_true: np.ndarray, y_score: np.ndarray) -> Optional[Dict[str, float]]:
    """AUC and metrics at the Youden-optimal threshold (max TPR - FPR).

    The Youden threshold is chosen *against the ground truth*; metrics derived
    from it are retrospective upper bounds (Table 1 top / Table 3 of the paper).
    Returns None if only one class is present.
    """
    y_true = y_true.astype(bool)
    if y_true.all() or not y_true.any():
        return None
    fpr, tpr, thr = roc_curve(y_true, y_score)
    k = int(np.argmax(tpr - fpr))
    out = metrics_at(y_true, y_score, thr[k])
    out.update(auc=float(roc_auc_score(y_true, y_score)), youden_threshold=float(thr[k]))
    return out


def auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(bool)
    if y_true.all() or not y_true.any():
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def soft_dice(y_true: np.ndarray, prob: np.ndarray, eps: float = 1e-8) -> float:
    """Soft Dice 2 * sum(p * g) / (sum(p) + sum(g)) for a probability-like map p in [0, 1]."""
    g = y_true.astype(np.float64)
    p = np.clip(prob.astype(np.float64), 0.0, 1.0)
    denom = p.sum() + g.sum()
    return float(2.0 * (p * g).sum() / denom) if denom > eps else float("nan")


def best_dice(y_true: np.ndarray, y_score: np.ndarray, n_steps: int = 100) -> Dict[str, float]:
    """Upper-bound Dice: best Dice over a grid of global thresholds."""
    y_true = y_true.astype(bool)
    if not y_true.any():
        return dict(best_dice=float("nan"), best_dice_threshold=float("nan"))
    qs = np.unique(np.quantile(y_score, np.linspace(0.0, 1.0, n_steps)))
    best, best_t = -1.0, float("nan")
    n_true = y_true.sum()
    for t in qs:
        pred = y_score >= t
        d = 2.0 * np.sum(pred & y_true) / (pred.sum() + n_true)
        if d > best:
            best, best_t = float(d), float(t)
    return dict(best_dice=best, best_dice_threshold=best_t)


def image_similarity(original: np.ndarray, recon: np.ndarray) -> Dict[str, float]:
    """SSIM and PSNR between an input slice and its reconstruction."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    o = original.astype(np.float64)
    r = recon.astype(np.float64)
    data_range = float(o.max() - o.min()) or 1.0
    return dict(ssim=float(structural_similarity(o, r, data_range=data_range)),
                psnr=float(peak_signal_noise_ratio(o, r, data_range=data_range)))
