#!/usr/bin/env python
"""Pre-processing of sagittal T2w pelvic MRI (Sec. 2 "Pre-Processing", Fig. 2 bottom).

Per case:
  1. read the image (NIfTI file or a DICOM series folder)
  2. resample to 256 x 256 x 30 voxels with linear interpolation, keeping the
     full field of view (masks: nearest neighbour)
  3. z-score normalisation followed by min-max rescaling to [0, 1]
  4. keep the largest connected component of the uterus mask and crop a
     96 x 96 in-plane window centred on the uterus bounding box, keeping only
     the n slices that contain uterine tissue  ->  96 x 96 x n
  5. crop lesion annotations (label maps) identically

The third image axis must be the slice (through-plane, mediolateral) axis,
which is the case for sagittal acquisitions converted from DICOM without
re-orientation.

Uterus masks are needed for cropping. They can come from any segmentation
model, manual annotation or the dataset itself (e.g. UMD). Binary or
multi-label masks both work (all labels > 0 = uterus).
Without masks, ``--no_mask`` falls back to a central crop of all slices.

Usage
-----
python scripts/preprocess.py \
    --images  raw/images  --uterus_masks raw/uterus  [--lesions raw/lesions] \
    --out_dir data/test
Outputs  <out_dir>/images/*.nii.gz, <out_dir>/uterus/*.nii.gz and (if given)
<out_dir>/lesions/*.nii.gz, all with identical filenames.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uadpelvis.utils import NIFTI_EXTENSIONS, strip_nifti_ext, write_json  # noqa: E402


def read_image(path: Path) -> sitk.Image:
    if path.is_dir():
        reader = sitk.ImageSeriesReader()
        series = reader.GetGDCMSeriesIDs(str(path))
        if not series:
            raise ValueError(f"No DICOM series found in {path}")
        if len(series) > 1:
            print(f"  [warn] {path.name}: {len(series)} DICOM series, using the first one")
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(path), series[0]))
        return reader.Execute()
    return sitk.ReadImage(str(path))


def resample_to_size(img: sitk.Image, size, interpolator) -> sitk.Image:
    """Resample to ``size`` voxels while preserving the physical field of view."""
    old_size = np.array(img.GetSize(), dtype=float)
    old_spacing = np.array(img.GetSpacing(), dtype=float)
    new_size = np.array(size, dtype=float)
    new_spacing = old_size * old_spacing / new_size
    # keep the outer edge of the field of view: shift the origin by half a voxel difference
    direction = np.array(img.GetDirection()).reshape(3, 3)
    shift = direction @ ((new_spacing - old_spacing) / 2.0)
    origin = np.array(img.GetOrigin()) + shift
    f = sitk.ResampleImageFilter()
    f.SetSize([int(s) for s in size])
    f.SetOutputSpacing(new_spacing.tolist())
    f.SetOutputOrigin(origin.tolist())
    f.SetOutputDirection(img.GetDirection())
    f.SetInterpolator(interpolator)
    f.SetDefaultPixelValue(0)
    return f.Execute(img)


def to_grid(label_map: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Resample a label map onto the (resampled) image grid with nearest neighbour."""
    return sitk.Resample(label_map, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0,
                         label_map.GetPixelID())


def normalise(img: sitk.Image) -> sitk.Image:
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    arr = (arr - arr.mean()) / (arr.std() + 1e-8)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(img)
    return out


def largest_component(mask: sitk.Image) -> sitk.Image:
    binary = sitk.Cast(mask > 0, sitk.sitkUInt8)
    cc = sitk.RelabelComponent(sitk.ConnectedComponent(binary), sortByObjectSize=True)
    return sitk.Cast(cc == 1, sitk.sitkUInt8)


def crop_box(mask: sitk.Image | None, size_xyz, crop: int):
    """Return (index, size) in (x, y, z) voxel coordinates of the crop region."""
    sx, sy, sz = size_xyz
    if mask is None:
        cx, cy, z0, z1 = sx // 2, sy // 2, 0, sz - 1
    else:
        arr = sitk.GetArrayFromImage(mask)  # (z, y, x)
        zz, yy, xx = np.nonzero(arr)
        if zz.size == 0:
            raise ValueError("empty uterus mask")
        cx = int(round((xx.min() + xx.max()) / 2))
        cy = int(round((yy.min() + yy.max()) / 2))
        z0, z1 = int(zz.min()), int(zz.max())
    x0 = int(np.clip(cx - crop // 2, 0, sx - crop))
    y0 = int(np.clip(cy - crop // 2, 0, sy - crop))
    return [x0, y0, z0], [crop, crop, z1 - z0 + 1]


def find_match(directory: Path | None, stem: str, suffixes=("",)):
    if directory is None:
        return None
    for suf in suffixes:
        for ext in NIFTI_EXTENSIONS:
            p = directory / f"{stem}{suf}{ext}"
            if p.exists():
                return p
        p = directory / f"{stem}{suf}"
        if p.is_dir():
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path,
                    help="Folder with NIfTI images or with one sub-folder (DICOM series) per case.")
    ap.add_argument("--uterus_masks", type=Path, default=None, help="Uterus segmentations (same names).")
    ap.add_argument("--lesions", type=Path, default=None, help="Optional lesion label maps (same names).")
    ap.add_argument("--mask_suffix", default="", help="Suffix of mask filenames, e.g. '_seg'.")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--size", type=int, nargs=3, default=[256, 256, 30], help="Resampled size (x y z).")
    ap.add_argument("--crop", type=int, default=96, help="In-plane crop size.")
    ap.add_argument("--no_mask", action="store_true", help="Central crop of all slices (no uterus mask).")
    args = ap.parse_args()

    if args.uterus_masks is None and not args.no_mask:
        ap.error("--uterus_masks is required (or pass --no_mask for a central crop)")

    cases = sorted(p for p in args.images.iterdir()
                   if not p.name.startswith(("._", ".")) and (p.is_dir() or p.name.endswith(NIFTI_EXTENSIONS)))
    if not cases:
        raise SystemExit(f"No NIfTI files or DICOM folders found in {args.images}")

    out_img, out_ut, out_les = (args.out_dir / d for d in ("images", "uterus", "lesions"))
    log = {"size": args.size, "crop": args.crop, "cases": {}}
    n_ok = 0
    for path in cases:
        stem = strip_nifti_ext(path)
        try:
            img = resample_to_size(read_image(path), args.size, sitk.sitkLinear)
            img = normalise(img)

            mask = None
            if not args.no_mask:
                mp = find_match(args.uterus_masks, stem, (args.mask_suffix, ""))
                if mp is None:
                    print(f"  [skip] {stem}: no uterus mask")
                    continue
                mask = largest_component(to_grid(sitk.ReadImage(str(mp)), img))

            index, size = crop_box(mask, img.GetSize(), args.crop)
            roi = lambda im: sitk.RegionOfInterest(im, size=size, index=index)  # noqa: E731

            out_img.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(sitk.Cast(roi(img), sitk.sitkFloat32), str(out_img / f"{stem}.nii.gz"))
            if mask is not None:
                out_ut.mkdir(parents=True, exist_ok=True)
                sitk.WriteImage(roi(mask), str(out_ut / f"{stem}.nii.gz"))

            lp = find_match(args.lesions, stem, (args.mask_suffix, ""))
            if lp is not None:
                les = to_grid(sitk.ReadImage(str(lp)), img)
                out_les.mkdir(parents=True, exist_ok=True)
                sitk.WriteImage(sitk.Cast(roi(les), sitk.sitkInt16), str(out_les / f"{stem}.nii.gz"))
            elif args.lesions is not None:
                print(f"  [warn] {stem}: no lesion annotation found")

            log["cases"][stem] = {"crop_index_xyz": index, "crop_size_xyz": size}
            n_ok += 1
            print(f"  {stem}: {size[0]}x{size[1]}x{size[2]} (crop start {index})")
        except Exception as e:  # keep going, report at the end
            print(f"  [error] {stem}: {e}")
            log["cases"][stem] = {"error": str(e)}

    write_json(log, args.out_dir / "preprocessing_log.json")
    print(f"\nPre-processed {n_ok}/{len(cases)} cases -> {args.out_dir}")


if __name__ == "__main__":
    main()
