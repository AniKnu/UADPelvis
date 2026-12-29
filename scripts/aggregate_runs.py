#!/usr/bin/env python
"""Seed sensitivity: mean and sample SD of the evaluation metrics across runs.

Metrics are first averaged by pathology within each run (``summary.csv`` from
evaluate.py), then the mean and sample standard deviation across runs is taken.

Usage
-----
python scripts/aggregate_runs.py --summaries results/seed*/eval/summary.csv --out results/seeds.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("auc", "accuracy", "precision", "sensitivity", "specificity", "auprc",
           "dice_patient_mean", "dice_pooled", "best_dice", "soft_dice", "fpr_pooled")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summaries", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    values = defaultdict(lambda: defaultdict(list))  # (annotator, label_name) -> metric -> [run values]
    for path in args.summaries:
        with open(path) as f:
            for r in csv.DictReader(f):
                key = (r.get("annotator", ""), r["label_name"])
                for m in METRICS:
                    if r.get(m) not in (None, "", "nan"):
                        values[key][m].append(float(r[m]))

    rows = []
    for (annot, name), d in sorted(values.items()):
        row = {"annotator": annot, "label_name": name, "n_runs": max(len(v) for v in d.values())}
        for m in METRICS:
            v = np.array(d.get(m, []), dtype=float)
            row[f"{m}_mean"] = float(np.mean(v)) if v.size else float("nan")
            row[f"{m}_sd"] = float(np.std(v, ddof=1)) if v.size > 1 else float("nan")
        rows.append(row)
        print(f"{annot:12s} {name:22s} runs={row['n_runs']}  AUC {row['auc_mean']:.3f} +- {row['auc_sd']:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
