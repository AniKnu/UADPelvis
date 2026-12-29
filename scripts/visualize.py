#!/usr/bin/env python
"""Figure of one case (cf. Fig. 5 / Fig. 7 of the paper):

annotation | original | reconstruction | residual | post-processed overlay | ROC

Usage
-----
python scripts/visualize.py --image data/test/images/case01.nii.gz \
    --recon results/recon/test/case01.nii.gz --lesion data/test/lesions/case01.nii.gz \
    [--slice 7] --out results/figures/case01.png

Without --slice, the slice with the largest annotated lesion area is shown.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uadpelvis.data import load_volume  # noqa: E402
from uadpelvis.postprocessing import PostProcConfig, anomaly_map, residual_map  # noqa: E402
from uadpelvis.utils import load_config, read_json  # noqa: E402

LESION_COLOURS = {3: "tab:blue", 4: "gold", 5: "cyan", 6: "magenta", 7: "saddlebrown",
                  8: "tab:green", 9: "tab:orange", 10: "tab:red"}


def show(ax, img, title, cmap="gray", vmin=0, vmax=1):
    ax.imshow(np.rot90(img), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--recon", required=True, type=Path)
    ap.add_argument("--lesion", type=Path, default=None)
    ap.add_argument("--slice", type=int, default=None)
    ap.add_argument("--calibration", type=Path, default=None, help="Draw the fixed-threshold contour.")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    labels = {int(k): v for k, v in cfg["evaluation"]["labels"].items()}
    pp = PostProcConfig.from_dict(cfg["postprocessing"])
    thr = None
    if args.calibration:
        cal = read_json(args.calibration)
        thr, pp = float(cal["threshold"]), PostProcConfig.from_dict(cal["postprocessing"])

    img, rec = load_volume(args.image), load_volume(args.recon)
    les = np.rint(load_volume(args.lesion)).astype(int) if args.lesion else None
    k = args.slice
    if k is None:
        if les is not None and np.isin(les, list(labels)).any():
            k = int(np.argmax(np.isin(les, list(labels)).sum(axis=(0, 1))))
        else:
            k = img.shape[-1] // 2
    x, xr = img[:, :, k], rec[:, :, k]
    amap = anomaly_map(x, xr, pp)
    amap_n = amap / amap.max() if amap.max() > 0 else amap

    n_cols = 6 if les is not None else 4
    fig, axes = plt.subplots(1, n_cols, figsize=(2.6 * n_cols, 2.9))
    i = 0
    if les is not None:
        show(axes[0], x, "annotation")
        for lab in [v for v in np.unique(les[:, :, k]) if v in labels]:
            axes[0].contour(np.rot90(les[:, :, k] == lab), levels=[0.5], colors=LESION_COLOURS.get(lab, "red"),
                            linewidths=1.2)
        i = 1
    show(axes[i], x, "original")
    show(axes[i + 1], xr, "reconstruction", cmap="turbo")
    show(axes[i + 2], residual_map(x, xr), "residual |x - x̂|", cmap="turbo")
    show(axes[i + 3], x, "anomaly overlay")
    axes[i + 3].imshow(np.rot90(amap_n), cmap="turbo", alpha=0.5, vmin=0, vmax=1)
    if thr is not None and (amap >= thr).any():
        axes[i + 3].contour(np.rot90(amap >= thr), levels=[0.5], colors="white", linewidths=0.8)

    if les is not None:
        ax = axes[-1]
        sl = les[:, :, k]
        for lab in [v for v in np.unique(sl) if v in labels]:
            pos = sl == lab
            valid = ~(np.isin(sl, list(labels)) & ~pos)
            y, s = pos[valid], amap[valid]
            if y.any() and not y.all():
                fpr, tpr, _ = roc_curve(y, s)
                ax.plot(fpr, tpr, color=LESION_COLOURS.get(lab, "red"),
                        label=f"{labels[lab]} ({roc_auc_score(y, s):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.6)
        ax.set_xlabel("FPR", fontsize=8)
        ax.set_ylabel("TPR", fontsize=8)
        ax.set_title("ROC (AUC)", fontsize=9)
        ax.legend(fontsize=6, loc="lower right")
        ax.set_aspect("equal")
    fig.suptitle(f"{args.image.name} - slice {k}", fontsize=9)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
