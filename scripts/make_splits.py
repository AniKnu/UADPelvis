#!/usr/bin/env python
"""Optional: split a healthy cohort into patient-disjoint train / calibration / test parts.

Use this if you do not have an independent healthy cohort for threshold
calibration (the paper used ten separately acquired healthy participants).
The resulting JSON can be passed to ``train.py --splits`` (only the ``train``
part is used for fitting) and to ``calibrate_threshold.py --splits``.

Usage
-----
python scripts/make_splits.py --data_dir data/healthy --out splits.json \
    --fractions 0.8 0.1 0.1 --patient_regex '^(sub-[0-9]+)_'
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uadpelvis.data import patient_level_split  # noqa: E402
from uadpelvis.utils import list_nifti, patient_id_from_name, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.8, 0.1, 0.1],
                    metavar=("TRAIN", "CALIB", "TEST"))
    ap.add_argument("--patient_regex", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    files = list_nifti(args.data_dir)
    if not files:
        raise SystemExit(f"No NIfTI files in {args.data_dir}")
    parts = patient_level_split(files, args.fractions, args.seed, args.patient_regex)
    names = ("train", "calibration", "test")
    splits = {n: [p.name for p in part] for n, part in zip(names, parts)}
    counts = {n: {"volumes": len(part),
                  "patients": len({patient_id_from_name(p, args.patient_regex) for p in part})}
              for n, part in zip(names, parts)}
    write_json({"seed": args.seed, "fractions": dict(zip(names, args.fractions)),
                "patient_regex": args.patient_regex, "counts": counts, "splits": splits}, args.out)
    print(f"Wrote {args.out}: {counts}")
    for n, c in counts.items():
        if c["volumes"] == 0:
            print(f"[warn] split '{n}' is empty: too few patients for these fractions")


if __name__ == "__main__":
    main()
