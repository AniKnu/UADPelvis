#!/usr/bin/env python
"""Memorisation filter for synthetic (DDPM-generated) slices (Sec. 2, "Diffusion Model
for Synthetic Image Generation").

Every synthetic image is compared with its nearest real training slice (highest
SSIM). Synthetic images with SSIM > 0.35 to any real slice are discarded; the
others are copied to --out_dir and can be used with ``train.py --synthetic_dir``.

The diffusion model itself is not part of this repository, see
Mueller et al., "Diffusing the Blind Spot: Uterine MRI Synthesis with Diffusion
Models", arXiv:2508.07903.

Usage
-----
python scripts/filter_synthetic.py --synthetic_dir raw_synthetic --real_dir data/healthy \
    --out_dir data/synthetic --max_ssim 0.35
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uadpelvis.data import load_volume  # noqa: E402
from uadpelvis.losses import _gaussian_window  # noqa: E402
from uadpelvis.utils import get_device, list_nifti  # noqa: E402


def ssim_one_vs_many(x: torch.Tensor, refs: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """SSIM of one image x (1,1,H,W) against N reference images (N,1,H,W); data range 1."""
    pad = window.shape[-1] // 2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    x = x.expand_as(refs)
    mu_x, mu_y = F.conv2d(x, window, padding=pad), F.conv2d(refs, window, padding=pad)
    sxx = F.conv2d(x * x, window, padding=pad) - mu_x ** 2
    syy = F.conv2d(refs * refs, window, padding=pad) - mu_y ** 2
    sxy = F.conv2d(x * refs, window, padding=pad) - mu_x * mu_y
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return m.flatten(1).mean(dim=1)


def to_slices(path: Path):
    vol = load_volume(path)
    return [vol[:, :, k] for k in range(vol.shape[-1]) if np.any(vol[:, :, k])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic_dir", required=True, type=Path)
    ap.add_argument("--real_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--max_ssim", type=float, default=0.35)
    ap.add_argument("--chunk", type=int, default=2048, help="Real slices compared per batch.")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    real = [s for f in list_nifti(args.real_dir) for s in to_slices(f)]
    if not real:
        raise SystemExit(f"No real slices in {args.real_dir}")
    shape = real[0].shape
    refs = torch.from_numpy(np.stack(real)[:, None].astype(np.float32)).to(device)
    window = _gaussian_window(7, device=device, dtype=torch.float32)
    print(f"{len(real)} real slices of size {shape}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, kept = [], 0
    for f in list_nifti(args.synthetic_dir):
        sl = load_volume(f)[:, :, 0]
        x = torch.from_numpy(sl.astype(np.float32))[None, None].to(device)
        if sl.shape != shape:
            x = F.interpolate(x, size=shape, mode="bilinear", align_corners=False)
        x = (x - x.min()) / (x.max() - x.min() + 1e-8)
        best = max(float(ssim_one_vs_many(x, refs[i:i + args.chunk], window).max())
                   for i in range(0, len(refs), args.chunk))
        keep = best <= args.max_ssim
        if keep:
            shutil.copy2(f, args.out_dir / f.name)
            kept += 1
        rows.append({"file": f.name, "max_ssim_to_real": best, "kept": keep})

    with open(args.out_dir / "ssim_filter.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "max_ssim_to_real", "kept"])
        w.writeheader()
        w.writerows(rows)
    print(f"kept {kept}/{len(rows)} synthetic images (max SSIM <= {args.max_ssim}) -> {args.out_dir}")


if __name__ == "__main__":
    main()
