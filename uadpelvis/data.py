"""Data loading: NIfTI volumes -> cached 2D sagittal slices (+ augmentation).

Expected input (see README, "Data preparation"): pre-processed NIfTI files whose
in-plane size is 96 x 96 and whose LAST axis is the slice (mediolateral) axis,
i.e. ``volume[:, :, k]`` is the k-th sagittal slice. Intensities in [0, 1].
2D NIfTI files (e.g. synthetic slices) are treated as volumes with one slice.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
from skimage import exposure
from torch.utils.data import Dataset

from .model import INPUT_SIZE
from .utils import patient_id_from_name


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------

def load_volume(path: str | Path, dtype=np.float32) -> np.ndarray:
    """Load a NIfTI file as an (H, W, S) array. 2D images become (H, W, 1)."""
    data = np.asanyarray(nib.load(str(path)).dataobj).astype(dtype)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim == 2:
        data = data[:, :, None]
    if data.ndim == 3 and data.shape[0] == 1 and data.shape[1] == data.shape[2] == INPUT_SIZE:
        data = np.transpose(data, (1, 2, 0))  # (1, H, W) slice files
    if data.ndim != 3:
        raise ValueError(f"{path}: expected a 2D or 3D image, got shape {data.shape}")
    return data


def save_volume(array: np.ndarray, path: str | Path, reference: Optional[str | Path] = None) -> None:
    """Save ``array`` as NIfTI, copying the affine/header of ``reference`` if given."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if reference is not None:
        ref = nib.load(str(reference))
        img = nib.Nifti1Image(array.astype(np.float32), ref.affine, ref.header)
        img.set_data_dtype(np.float32)
    else:
        img = nib.Nifti1Image(array.astype(np.float32), np.eye(4))
    nib.save(img, str(path))


# ----------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------

def _clahe(img: np.ndarray, clip_limit: float) -> np.ndarray:
    if float(img.max() - img.min()) < 1e-8:
        return img
    return exposure.equalize_adapthist(np.clip(img, 0.0, 1.0), clip_limit=clip_limit).astype(np.float32)


class SliceAugmenter:
    """Creates augmented copies of a 2D slice.

    Presets
    -------
    ``intensity``  : contrast augmentation used to train the model of the paper.
                     Each copy independently applies CLAHE (clip 0.005, p=0.3),
                     CLAHE (clip 0.03, p=0.1) and a log transform log(1+x) (p=0.3).
    ``flip_clahe`` : horizontal flip (p=0.9), vertical flip (p=0.7) and
                     CLAHE (clip 0.03, p=0.7), as described in the paper text.
    ``none``       : no augmentation.

    A copy is only kept if at least one transform was applied, so each slice
    contributes between 0 and ``copies`` augmented versions.
    """

    PRESETS = ("intensity", "flip_clahe", "none")

    def __init__(self, preset: str = "intensity", copies: int = 3, seed: int = 42):
        if preset not in self.PRESETS:
            raise ValueError(f"Unknown augmentation preset '{preset}', choose from {self.PRESETS}")
        self.preset = preset
        self.copies = copies if preset != "none" else 0
        self.rng = random.Random(seed)

    def _one(self, img: np.ndarray) -> Optional[np.ndarray]:
        r = self.rng.random
        applied = False
        out = img
        if self.preset == "intensity":
            if r() < 0.3:
                out, applied = _clahe(out, 0.005), True
            if r() < 0.1:
                out, applied = _clahe(out, 0.03), True
            if r() < 0.3:
                out, applied = np.log1p(np.clip(out, 0.0, None)).astype(np.float32), True
        elif self.preset == "flip_clahe":
            if r() < 0.9:
                out, applied = out[:, ::-1], True
            if r() < 0.7:
                out, applied = out[::-1, :], True
            if r() < 0.7:
                out, applied = _clahe(np.ascontiguousarray(out), 0.03), True
        return np.ascontiguousarray(out, dtype=np.float32) if applied else None

    def __call__(self, img: np.ndarray) -> List[np.ndarray]:
        copies = []
        for _ in range(self.copies):
            aug = self._one(img)
            if aug is not None:
                copies.append(aug)
        return copies


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------

class SliceDataset(Dataset):
    """All 2D slices of a list of volumes, cached in memory.

    Augmented copies are generated once while caching (as in the original
    implementation), which keeps training fast for the small 96 x 96 slices.
    """

    def __init__(self, files: Sequence[str | Path], augmenter: Optional[SliceAugmenter] = None,
                 skip_empty: bool = True, verbose: bool = True):
        self.files = [Path(f) for f in files]
        self.slices: List[np.ndarray] = []
        self.n_original = 0
        for f in self.files:
            vol = load_volume(f)
            if vol.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
                raise ValueError(
                    f"{f}: in-plane size {vol.shape[:2]} != ({INPUT_SIZE}, {INPUT_SIZE}). "
                    "Run scripts/preprocess.py first (96 x 96 uterus-centred crops).")
            for k in range(vol.shape[-1]):
                sl = np.ascontiguousarray(vol[:, :, k], dtype=np.float32)
                if skip_empty and not np.any(sl):
                    continue
                self.slices.append(sl)
                self.n_original += 1
                if augmenter is not None:
                    self.slices.extend(augmenter(sl))
        if verbose:
            print(f"  cached {len(self.slices)} slices from {len(self.files)} files "
                  f"({self.n_original} original + {len(self.slices) - self.n_original} augmented)")

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.slices[idx]).unsqueeze(0)


# ----------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------

def group_by_patient(files: Sequence[str | Path], patient_regex: Optional[str] = None) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = defaultdict(list)
    for f in files:
        groups[patient_id_from_name(f, patient_regex)].append(Path(f))
    return dict(groups)


def patient_level_split(files: Sequence[str | Path], fractions: Sequence[float], seed: int = 42,
                        patient_regex: Optional[str] = None) -> List[List[Path]]:
    """Split ``files`` into len(fractions) patient-disjoint parts."""
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    groups = group_by_patient(files, patient_regex)
    patients = sorted(groups)
    random.Random(seed).shuffle(patients)
    bounds = np.cumsum([0.0] + list(fractions)) * len(patients)
    bounds = np.round(bounds).astype(int)
    parts = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        parts.append(sorted(f for p in patients[a:b] for f in groups[p]))
    return parts


def train_val_split(files: Sequence[str | Path], val_fraction: float = 0.2, seed: int = 42,
                    patient_regex: Optional[str] = None) -> Tuple[List[Path], List[Path]]:
    train, val = patient_level_split(files, [1.0 - val_fraction, val_fraction], seed, patient_regex)
    if not train or not val:
        raise RuntimeError("Train/validation split produced an empty part; add more volumes "
                           "or change data.val_fraction.")
    return train, val


def select_synthetic(files: Sequence[str | Path], fraction: float, seed: int = 42) -> List[Path]:
    """Random subset of the synthetic files (synthetic data is used for training only)."""
    files = sorted(Path(f) for f in files)
    if fraction >= 1.0:
        return files
    n = int(len(files) * fraction)
    return sorted(random.Random(seed).sample(files, n))
