#!/usr/bin/env python
"""Pixel-level evaluation of the anomaly maps against lesion annotations.

For every slice and every lesion label present on it, the post-processed
anomaly map is compared with the annotation. Pixels of OTHER lesion types on
the same slice are removed from both classes (``evaluation.exclude_other_lesions``).

Reported metrics (cf. Table 1 / Table 3 of the paper)
----------------------------------------------------
Threshold from the ROC curve (retrospective, uses the ground truth):
    AUC, accuracy, precision, sensitivity, specificity at the Youden-optimal
    threshold, computed per slice, averaged per patient, then across patients.
Threshold-free:
    AUPRC per patient (pixels of all lesion slices pooled).
Fixed threshold from calibrate_threshold.py (healthy data only):
    Dice per patient (mean +- SD, median [IQR]), pooled Dice over all patients,
    upper-bound Dice (best global threshold), soft Dice and pixel FPR.

Soft Dice uses the anomaly map divided by its slice maximum as a probability map.

Usage
-----
# one annotation set
python scripts/evaluate.py --images data/test/images --recons results/recon/test \
    --lesions data/test/lesions --calibration results/calibration.json --out_dir results/eval

# several annotators: <lesions_root>/<annotator>/<case>.nii.gz
python scripts/evaluate.py ... --lesions_root data/test/annotations --annotators reader1 reader2

# healthy test cohort (false positives only)
python scripts/evaluate.py --healthy --images data/healthy_test/images \
    --recons results/recon/healthy_test --calibration results/calibration.json --out_dir results/eval_healthy
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uadpelvis import metrics as M  # noqa: E402
from uadpelvis.data import load_volume  # noqa: E402
from uadpelvis.postprocessing import PostProcConfig, anomaly_map, region_mask  # noqa: E402
from uadpelvis.utils import (find_partner, list_nifti, load_config, patient_id_from_name,  # noqa: E402
                             read_json, strip_nifti_ext, write_json)

ROC_KEYS = ("auc", "accuracy", "precision", "sensitivity", "specificity")
FIXED_KEYS = ("dice", "soft_dice", "fpr", "sensitivity", "specificity", "precision")


def nanmean(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def nanstd(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanstd(x, ddof=1)) if np.isfinite(x).sum() > 1 else float("nan")


def write_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def iter_cases(images: Path, recons: Path):
    for f in list_nifti(images):
        rp = find_partner(recons, f)
        if rp is None:
            print(f"  [skip] {f.name}: no reconstruction")
            continue
        img, rec = load_volume(f), load_volume(rp)
        if img.shape != rec.shape:
            print(f"  [skip] {f.name}: image {img.shape} vs reconstruction {rec.shape}")
            continue
        yield f, img, rec


# ----------------------------------------------------------------------------
# Lesion evaluation
# ----------------------------------------------------------------------------

def evaluate_lesions(args, cfg, pp, thr, lesion_dir: Path, out_dir: Path, tag: str):
    ecfg = cfg["evaluation"]
    labels = {int(k): v for k, v in ecfg["labels"].items()}
    regex = cfg["data"]["patient_regex"]

    slice_rows = []
    # (patient, label) -> pooled arrays and per-slice ROC metrics
    pools = defaultdict(lambda: {"y": [], "s": [], "p": [], "roc": defaultdict(list), "cases": set()})
    n_cases = 0

    for f, img, rec in iter_cases(args.images, args.recons):
        lp = find_partner(lesion_dir, f, args.lesion_suffix)
        if lp is None:
            print(f"  [skip] {f.name}: no annotation in {lesion_dir}")
            continue
        les = np.rint(load_volume(lp)).astype(np.int32)
        if les.shape != img.shape:
            print(f"  [skip] {f.name}: annotation {les.shape} vs image {img.shape}")
            continue
        n_cases += 1
        case, patient = strip_nifti_ext(f), patient_id_from_name(f, regex)

        for k in range(img.shape[-1]):
            sl_les = les[:, :, k]
            present = [int(v) for v in np.unique(sl_les) if int(v) in labels]
            if not present or not np.any(img[:, :, k]):
                continue
            amap = anomaly_map(img[:, :, k], rec[:, :, k], pp)
            prob = amap / amap.max() if amap.max() > 0 else amap
            region = region_mask(img[:, :, k], ecfg["region"])
            lesion_any = np.isin(sl_les, list(labels))

            for lab in present:
                pos = sl_les == lab
                valid = region & ~(lesion_any & ~pos) if ecfg["exclude_other_lesions"] else region
                y, s = pos[valid], amap[valid]
                if not y.any() or y.all():
                    continue
                roc = M.roc_youden(y, s)
                row = dict(annotator=tag, case=case, patient=patient, slice=k, label=lab,
                           label_name=labels[lab], n_pixels=int(y.size), n_lesion_pixels=int(y.sum()),
                           auprc=M.auprc(y, s))
                row.update({key: roc[key] for key in ROC_KEYS})
                row["youden_threshold"] = roc["youden_threshold"]
                if thr is not None:
                    fixed = M.metrics_at(y, s, thr)
                    row.update({f"fixed_{key}": fixed[key] for key in ("dice", "fpr", "sensitivity")})
                slice_rows.append(row)

                pool = pools[(patient, lab)]
                pool["y"].append(y)
                pool["s"].append(s.astype(np.float32))
                pool["p"].append(prob[valid].astype(np.float32))
                pool["cases"].add(case)
                for key in ROC_KEYS:
                    pool["roc"][key].append(roc[key])

    # ---------------- per patient ----------------
    patient_rows = []
    per_label_pixels = defaultdict(lambda: {"y": [], "s": []})
    for (patient, lab), pool in sorted(pools.items()):
        y, s, p = (np.concatenate(pool[k]) for k in ("y", "s", "p"))
        row = dict(annotator=tag, patient=patient, label=lab, label_name=labels[lab],
                   n_cases=len(pool["cases"]), n_slices=len(pool["y"]),
                   n_pixels=int(y.size), n_lesion_pixels=int(y.sum()))
        row.update({key: nanmean(v) for key, v in pool["roc"].items()})
        row["auprc"] = M.auprc(y, s)
        if thr is not None:
            fixed = M.metrics_at(y, s, thr)
            row.update({f"fixed_{key}": fixed[key] for key in ("dice", "fpr", "sensitivity", "specificity", "precision")})
            row["fixed_soft_dice"] = M.soft_dice(y, p)
        patient_rows.append(row)
        per_label_pixels[lab]["y"].append(y)
        per_label_pixels[lab]["s"].append(s)

    # ---------------- per label summary ----------------
    summary_rows = []
    for lab in sorted({r["label"] for r in patient_rows}):
        rows = [r for r in patient_rows if r["label"] == lab]
        srow = dict(annotator=tag, label=lab, label_name=labels[lab], n_patients=len(rows),
                    n_slices=int(sum(r["n_slices"] for r in rows)))
        for key in ROC_KEYS + ("auprc",):
            vals = [r[key] for r in rows]
            srow[key], srow[f"{key}_sd"] = nanmean(vals), nanstd(vals)
        if thr is not None:
            dice = np.array([r["fixed_dice"] for r in rows], dtype=float)
            srow["dice_patient_mean"], srow["dice_patient_sd"] = nanmean(dice), nanstd(dice)
            srow["dice_patient_median"] = float(np.nanmedian(dice))
            srow["dice_patient_q1"], srow["dice_patient_q3"] = (float(q) for q in np.nanpercentile(dice, [25, 75]))
            soft = [r["fixed_soft_dice"] for r in rows]
            srow["soft_dice"], srow["soft_dice_sd"] = nanmean(soft), nanstd(soft)
            y = np.concatenate(per_label_pixels[lab]["y"])
            s = np.concatenate(per_label_pixels[lab]["s"])
            pooled = M.metrics_at(y, s, thr)
            srow["dice_pooled"], srow["fpr_pooled"] = pooled["dice"], pooled["fpr"]
            srow.update(M.best_dice(y, s))
        summary_rows.append(srow)

    if summary_rows:  # "Overall average" = mean over pathologies, as in the paper
        avg = dict(annotator=tag, label="all", label_name="Overall average",
                   n_patients=len({r["patient"] for r in patient_rows}),
                   n_slices=int(sum(r["n_slices"] for r in summary_rows)))
        for key in summary_rows[0]:
            if key not in avg and isinstance(summary_rows[0][key], float) and not key.endswith("_sd"):
                avg[key] = nanmean([r[key] for r in summary_rows])
        summary_rows.append(avg)

    write_csv(slice_rows, out_dir / "per_slice.csv")
    write_csv(patient_rows, out_dir / "per_patient.csv")
    write_csv(summary_rows, out_dir / "summary.csv")
    print_summary(tag, summary_rows, thr is not None, n_cases)
    return summary_rows


def print_summary(tag, rows, fixed, n_cases):
    print(f"\n=== {tag}: {n_cases} cases ===")
    head = f"{'label':22s} {'pat':>4s} {'AUC':>6s} {'Acc':>6s} {'Prec':>6s} {'Sens':>6s} {'Spec':>6s} {'AUPRC':>6s}"
    if fixed:
        head += f" {'Dice':>6s} {'ubDice':>6s} {'soft':>6s} {'FPR':>6s}"
    print(head)
    for r in rows:
        line = (f"{r['label_name'][:22]:22s} {r['n_patients']:4d} {r['auc']:6.3f} {r['accuracy']:6.3f} "
                f"{r['precision']:6.3f} {r['sensitivity']:6.3f} {r['specificity']:6.3f} {r['auprc']:6.3f}")
        if fixed:
            line += (f" {r['dice_patient_mean']:6.3f} {r['best_dice']:6.3f} {r['soft_dice']:6.3f} "
                     f"{r['fpr_pooled']:6.3f}")
        print(line)


# ----------------------------------------------------------------------------
# Healthy evaluation
# ----------------------------------------------------------------------------

def evaluate_healthy(args, cfg, pp, thr, out_dir: Path):
    ecfg, regex = cfg["evaluation"], cfg["data"]["patient_regex"]
    case_rows = []
    for f, img, rec in iter_cases(args.images, args.recons):
        n_px = n_fp = n_flagged = n_sl = 0
        for k in range(img.shape[-1]):
            if not np.any(img[:, :, k]):
                continue
            amap = anomaly_map(img[:, :, k], rec[:, :, k], pp)
            reg = region_mask(img[:, :, k], ecfg["region"])
            fp = int(np.sum(amap[reg] >= thr))
            n_px, n_fp, n_sl = n_px + int(reg.sum()), n_fp + fp, n_sl + 1
            n_flagged += int(fp > 0)
        case_rows.append(dict(case=strip_nifti_ext(f), patient=patient_id_from_name(f, regex), n_slices=n_sl,
                              n_pixels=n_px, fp_pixels=n_fp, fpr=n_fp / n_px if n_px else float("nan"),
                              flagged_slice_fraction=n_flagged / n_sl if n_sl else float("nan")))
    by_patient = defaultdict(list)
    for r in case_rows:
        by_patient[r["patient"]].append(r)
    fprs = [sum(r["fp_pixels"] for r in rs) / max(1, sum(r["n_pixels"] for r in rs)) for rs in by_patient.values()]
    summary = dict(n_cases=len(case_rows), n_patients=len(by_patient), threshold=thr,
                   fpr_patient_mean=nanmean(fprs), fpr_patient_sd=nanstd(fprs),
                   fpr_pooled=sum(r["fp_pixels"] for r in case_rows) / max(1, sum(r["n_pixels"] for r in case_rows)))
    write_csv(case_rows, out_dir / "per_case.csv")
    write_json(summary, out_dir / "summary.json")
    print(f"healthy cohort: {summary['n_patients']} patients, pixel FPR {summary['fpr_patient_mean']:.4f} "
          f"+- {summary['fpr_patient_sd']:.4f} (pooled {summary['fpr_pooled']:.4f})")


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--recons", required=True, type=Path)
    ap.add_argument("--lesions", type=Path, default=None, help="Lesion label maps (same filenames).")
    ap.add_argument("--lesions_root", type=Path, default=None, help="Folder with one sub-folder per annotator.")
    ap.add_argument("--annotators", nargs="*", default=None, help="Sub-folders of --lesions_root (default: all).")
    ap.add_argument("--lesion_suffix", default="", help="Suffix of annotation filenames, e.g. '_seg'.")
    ap.add_argument("--calibration", type=Path, default=None, help="JSON from calibrate_threshold.py.")
    ap.add_argument("--healthy", action="store_true", help="Healthy cohort: false-positive analysis only.")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    pp = PostProcConfig.from_dict(cfg["postprocessing"])
    thr = None
    if args.calibration:
        cal = read_json(args.calibration)
        thr = float(cal["threshold"])
        if PostProcConfig.from_dict(cal.get("postprocessing")) != pp:
            print("[warn] post-processing settings differ from those used for calibration; "
                  "using the calibration settings")
            pp = PostProcConfig.from_dict(cal["postprocessing"])
        if cal.get("region", cfg["evaluation"]["region"]) != cfg["evaluation"]["region"]:
            print(f"[warn] evaluation region '{cfg['evaluation']['region']}' differs from calibration "
                  f"region '{cal['region']}'")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.healthy:
        if thr is None:
            raise SystemExit("--healthy requires --calibration")
        evaluate_healthy(args, cfg, pp, thr, args.out_dir)
        return

    if args.lesions is not None:
        runs = [("annotation", args.lesions, args.out_dir)]
    elif args.lesions_root is not None:
        names = args.annotators or sorted(p.name for p in args.lesions_root.iterdir()
                                          if p.is_dir() and not p.name.startswith("."))
        runs = [(n, args.lesions_root / n, args.out_dir / n) for n in names]
    else:
        raise SystemExit("Give --lesions, --lesions_root or --healthy")
    if thr is None:
        print("[info] no --calibration given: fixed-threshold metrics (Dice, FPR) are skipped")

    all_rows = []
    for tag, d, out in runs:
        if not d.is_dir():
            print(f"[warn] missing annotation folder {d}")
            continue
        all_rows += evaluate_lesions(args, cfg, pp, thr, d, out, tag)
    if len(runs) > 1:
        write_csv(all_rows, args.out_dir / "summary_all_annotators.csv")
    write_json({"config": cfg, "threshold": thr, "postprocessing": pp.to_dict()}, args.out_dir / "evaluation_info.json")


if __name__ == "__main__":
    main()
