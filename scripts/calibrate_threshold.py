#!/usr/bin/env python
"""Fix ONE anomaly-score threshold using healthy data only.

The threshold is the 95th percentile (``evaluation.calibration_percentile``) of
all post-processed anomaly scores of an independent healthy cohort that was
used neither for training nor for validation. No lesion annotation is used.

Usage
-----
python scripts/calibrate_threshold.py \
    --images data/calibration/images --recons results/recon/calibration \
    --out results/calibration.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uadpelvis.data import load_volume  # noqa: E402
from uadpelvis.postprocessing import PostProcConfig, anomaly_map, calibrate_threshold, region_mask  # noqa: E402
from uadpelvis.utils import find_partner, list_nifti, load_config, read_json, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="Healthy calibration volumes.")
    ap.add_argument("--recons", required=True, type=Path, help="Their reconstructions (same filenames).")
    ap.add_argument("--out", required=True, type=Path, help="Output JSON.")
    ap.add_argument("--splits", type=Path, default=None,
                    help="Optional JSON from make_splits.py; only its 'calibration' files are used.")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    pp = PostProcConfig.from_dict(cfg["postprocessing"])
    ecfg = cfg["evaluation"]

    files = list_nifti(args.images)
    if args.splits:
        allowed = set(read_json(args.splits)["splits"]["calibration"])
        files = [f for f in files if f.name in allowed]
    scores, n_slices, n_vol = [], 0, 0
    for f in files:
        rp = find_partner(args.recons, f)
        if rp is None:
            print(f"  [skip] {f.name}: no reconstruction")
            continue
        img, rec = load_volume(f), load_volume(rp)
        if img.shape != rec.shape:
            print(f"  [skip] {f.name}: shape mismatch {img.shape} vs {rec.shape}")
            continue
        n_vol += 1
        for k in range(img.shape[-1]):
            if not np.any(img[:, :, k]):
                continue
            amap = anomaly_map(img[:, :, k], rec[:, :, k], pp)
            scores.append(amap[region_mask(img[:, :, k], ecfg["region"])])
            n_slices += 1
    if not scores:
        raise SystemExit("No calibration slices processed; check --images / --recons.")

    result = calibrate_threshold(scores, ecfg["calibration_percentile"])
    result.update(region=ecfg["region"], postprocessing=pp.to_dict(), n_volumes=n_vol, n_slices=n_slices,
                  images=str(args.images), recons=str(args.recons))
    write_json(result, args.out)
    print(f"threshold = {result['threshold']:.6g} ({result['percentile']}th percentile of "
          f"{result['n_pixels']:,} healthy pixels, {n_vol} volumes / {n_slices} slices) -> {args.out}")


if __name__ == "__main__":
    main()
