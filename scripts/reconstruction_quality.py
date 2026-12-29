#!/usr/bin/env python
"""Reconstruction quality gap between healthy and pathological data (Sec. 3,
"Reconstruction Quality Analysis").

SSIM and PSNR between input and reconstruction are computed per slice for each
group, and the first two groups are compared with a two-sided Mann-Whitney U test.

Usage
-----
python scripts/reconstruction_quality.py \
    --group healthy_val  data/healthy_val/images   results/recon/healthy_val \
    --group pathological data/test/images          results/recon/test \
    --out results/reconstruction_quality.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uadpelvis.data import load_volume  # noqa: E402
from uadpelvis.metrics import image_similarity  # noqa: E402
from uadpelvis.utils import find_partner, list_nifti, strip_nifti_ext, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs=3, action="append", required=True, metavar=("NAME", "IMAGES", "RECONS"))
    ap.add_argument("--out", required=True, type=Path, help="Per-slice CSV (a JSON summary is written next to it).")
    args = ap.parse_args()

    rows = []
    for name, images, recons in args.group:
        for f in list_nifti(images):
            rp = find_partner(recons, f)
            if rp is None:
                continue
            img, rec = load_volume(f), load_volume(rp)
            for k in range(img.shape[-1]):
                if not np.any(img[:, :, k]):
                    continue
                rows.append(dict(group=name, case=strip_nifti_ext(f), slice=k,
                                 **image_similarity(img[:, :, k], rec[:, :, k])))
    if not rows:
        raise SystemExit("No slices found.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {"groups": {}}
    names = [g[0] for g in args.group]
    for n in names:
        sub = [r for r in rows if r["group"] == n]
        summary["groups"][n] = {m: {"mean": float(np.mean([r[m] for r in sub])),
                                    "sd": float(np.std([r[m] for r in sub], ddof=1)) if len(sub) > 1 else 0.0}
                                for m in ("ssim", "psnr")}
        summary["groups"][n]["n_slices"] = len(sub)
        g = summary["groups"][n]
        print(f"{n:20s} n={len(sub):5d}  SSIM {g['ssim']['mean']:.3f} +- {g['ssim']['sd']:.3f}   "
              f"PSNR {g['psnr']['mean']:.1f} +- {g['psnr']['sd']:.1f} dB")
    if len(names) >= 2:
        a, b = names[:2]
        for m in ("ssim", "psnr"):
            xa = [r[m] for r in rows if r["group"] == a]
            xb = [r[m] for r in rows if r["group"] == b]
            u, p = mannwhitneyu(xa, xb, alternative="two-sided")
            summary[f"mannwhitney_{m}"] = {"U": float(u), "p": float(p),
                                           "delta_mean": float(np.mean(xa) - np.mean(xb))}
            print(f"{m.upper()}: delta = {np.mean(xa) - np.mean(xb):.3f}, Mann-Whitney U p = {p:.2e}")
    write_json(summary, args.out.with_suffix(".json"))


if __name__ == "__main__":
    main()
