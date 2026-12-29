"""Post-processing of reconstruction residuals into anomaly maps (Sec. 2, "Post-Processing").

For each 2D slice:

1. residual  r = |x - x_hat|
2. suppress low-magnitude errors: r[r < P20(r)] = 0   (20th percentile of the slice)
3. multiply with a radial Gaussian weight centred on the (uterus-centred) crop:
       mask = exp(-d^2 / (2 r^2)),  d = Euclidean distance to the image centre, r = 30 px
4. median filter (kernel size 5)
5. square the map to emphasise high errors

A single operating threshold is calibrated on healthy data only: the
95th percentile of all anomaly scores of an independent healthy cohort
(:func:`calibrate_threshold`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Iterable, Optional

import numpy as np
from scipy.ndimage import median_filter


@dataclass
class PostProcConfig:
    threshold_percentile: float = 20.0
    use_radial_mask: bool = True
    radial_sigma: float = 30.0
    median_size: int = 5
    square: bool = True

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "PostProcConfig":
        d = d or {}
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self) -> dict:
        return asdict(self)


def radial_weight(shape, sigma: float) -> np.ndarray:
    cy, cx = shape[0] // 2, shape[1] // 2
    y, x = np.ogrid[: shape[0], : shape[1]]
    d2 = (x - cx) ** 2 + (y - cy) ** 2
    return np.exp(-d2 / (2.0 * sigma ** 2))


def residual_map(original: np.ndarray, recon: np.ndarray) -> np.ndarray:
    return np.abs(original.astype(np.float64) - recon.astype(np.float64))


def anomaly_map(original: np.ndarray, recon: np.ndarray, cfg: PostProcConfig = PostProcConfig()) -> np.ndarray:
    """Post-processed anomaly map of one 2D slice (same shape as the input)."""
    diff = residual_map(original, recon)
    if cfg.threshold_percentile > 0:
        thr = np.percentile(diff, cfg.threshold_percentile)
        diff = np.where(diff >= thr, diff, 0.0)
    if cfg.use_radial_mask:
        diff = diff * radial_weight(diff.shape, cfg.radial_sigma)
    if cfg.median_size and cfg.median_size > 1:
        diff = median_filter(diff, size=cfg.median_size)
    if cfg.square:
        diff = diff ** 2
    return diff


def anomaly_map_volume(original: np.ndarray, recon: np.ndarray, cfg: PostProcConfig = PostProcConfig()) -> np.ndarray:
    """Apply :func:`anomaly_map` slice by slice along the last axis."""
    out = np.zeros(original.shape, dtype=np.float64)
    for k in range(original.shape[-1]):
        out[:, :, k] = anomaly_map(original[:, :, k], recon[:, :, k], cfg)
    return out


def region_mask(original: np.ndarray, mode: str = "all", eps: float = 1e-6) -> np.ndarray:
    """Pixels that count towards the metrics: ``all`` pixels of the crop or only
    ``nonzero`` (foreground) pixels."""
    if mode == "all":
        return np.ones(original.shape, dtype=bool)
    if mode == "nonzero":
        return np.abs(original) > eps
    raise ValueError(f"Unknown region mode '{mode}' (use 'all' or 'nonzero')")


def calibrate_threshold(score_arrays: Iterable[np.ndarray], percentile: float = 95.0) -> dict:
    """Operating threshold = ``percentile`` of the pooled healthy anomaly scores."""
    pooled = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in score_arrays])
    if pooled.size == 0:
        raise ValueError("No calibration scores given")
    qs = (50, 90, 95, 99, 99.5, 99.9)
    return {
        "threshold": float(np.percentile(pooled, percentile)),
        "percentile": float(percentile),
        "n_pixels": int(pooled.size),
        "score_quantiles": {str(q): float(np.percentile(pooled, q)) for q in qs},
    }
