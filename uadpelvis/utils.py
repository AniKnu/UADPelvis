"""Generic helpers: configuration, seeding, devices, file handling."""

from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "default.yaml"
NIFTI_EXTENSIONS = (".nii.gz", ".nii")


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

def _deep_update(base: dict, other: dict) -> dict:
    for k, v in other.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: Optional[str | Path] = None, overrides: Iterable[str] = ()) -> dict:
    """Load the default config, optionally update it with a user YAML file and
    ``key.subkey=value`` overrides from the command line."""
    with open(DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        with open(path) as f:
            _deep_update(cfg, yaml.safe_load(f) or {})
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like key.subkey=value")
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(copy.deepcopy(cfg), f, sort_keys=False)


# ----------------------------------------------------------------------------
# Reproducibility / devices
# ----------------------------------------------------------------------------

def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 - signature required by DataLoader
    base = torch.initial_seed() % 2 ** 32
    np.random.seed(base)
    random.seed(base)


def get_device(name: Optional[str] = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# ----------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------

def strip_nifti_ext(name: str | Path) -> str:
    name = Path(name).name
    for ext in NIFTI_EXTENSIONS:
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def list_nifti(directory: str | Path, recursive: bool = False) -> List[Path]:
    """Sorted list of NIfTI files in ``directory`` (macOS ``._*`` files ignored)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    pattern = "**/*" if recursive else "*"
    files = [p for p in directory.glob(pattern)
             if p.is_file() and p.name.endswith(NIFTI_EXTENSIONS) and not p.name.startswith("._")]
    return sorted(files)


def patient_id_from_name(filename: str | Path, patient_regex: Optional[str] = None) -> str:
    """Patient identifier used for patient-level splitting and aggregation.

    If ``patient_regex`` is given, the first capture group (or the whole match)
    is used. Otherwise every volume is treated as its own patient.
    """
    stem = strip_nifti_ext(filename)
    if patient_regex:
        m = re.search(patient_regex, stem)
        if m:
            return m.group(1) if m.groups() else m.group(0)
    return stem


def write_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    return path


def read_json(path: str | Path) -> Dict:
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def find_partner(directory: str | Path, reference: str | Path, suffix: str = "") -> Optional[Path]:
    """File in ``directory`` that belongs to ``reference`` (same stem, optional suffix,
    either NIfTI extension)."""
    stem = strip_nifti_ext(reference)
    for s in (suffix, "") if suffix else ("",):
        for ext in NIFTI_EXTENSIONS:
            p = Path(directory) / f"{stem}{s}{ext}"
            if p.exists():
                return p
    return None
