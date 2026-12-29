#!/usr/bin/env python
"""Reconstruct pre-processed volumes (or 2D slices) with a trained ResVAE.

Every input file is reconstructed slice by slice along its last axis and
written to --output_dir with the SAME filename, so originals, reconstructions
and lesion masks can be matched by name in the later steps.

Usage
-----
python scripts/reconstruct.py --checkpoint runs/resvae/checkpoints/best.pt \
    --input_dir data/test/images --output_dir results/recon/test

Intensity matching (default, as in the paper's evaluation): each reconstructed
slice is min-max rescaled to the intensity range of its input slice,
    x_hat' = (x_hat - min(x_hat)) / (max(x_hat) - min(x_hat)) * (max(x) - min(x)) + min(x),
before it is saved. ``--no_rescale`` saves the raw decoder output instead.
Use the same setting for the calibration and the test data.

Timing: ``--benchmark`` reports the single-slice forward time (batch size 1,
after warm-up), i.e. the reconstruction latency reported in the paper
(10.8 ms / slice, ~92.6 frames per second on an Apple M3 GPU).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uadpelvis.data import load_volume, save_volume  # noqa: E402
from uadpelvis.model import INPUT_SIZE, load_model  # noqa: E402
from uadpelvis.utils import get_device, list_nifti, set_seed, synchronize, write_json  # noqa: E402


def rescale_to_input(recon: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Min-max rescale every reconstructed slice to the intensity range of its input slice."""
    out = np.empty_like(recon)
    for k in range(recon.shape[-1]):
        r, x = recon[:, :, k], original[:, :, k]
        r = (r - r.min()) / (r.max() - r.min() + 1e-7)
        out[:, :, k] = r * (x.max() - x.min() + 1e-7) + x.min()
    return out


@torch.no_grad()
def reconstruct_volume(model, vol: np.ndarray, device, batch_size: int, sample: bool) -> np.ndarray:
    x = torch.from_numpy(np.transpose(vol, (2, 0, 1))[:, None].astype(np.float32))  # (S, 1, H, W)
    out = []
    for i in range(0, x.shape[0], batch_size):
        out.append(model.reconstruct(x[i:i + batch_size].to(device), sample=sample).cpu())
    recon = torch.cat(out)[:, 0].numpy()
    return np.transpose(recon, (1, 2, 0))


@torch.no_grad()
def benchmark(model, device, n: int = 200, warmup: int = 20) -> dict:
    x = torch.rand(1, 1, INPUT_SIZE, INPUT_SIZE, device=device)
    for _ in range(warmup):
        model.reconstruct(x)
    synchronize(device)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.reconstruct(x)
        synchronize(device)
        times.append(time.perf_counter() - t0)
    ms = 1000 * float(np.mean(times))
    return {"device": str(device), "n": n, "ms_per_slice_mean": ms,
            "ms_per_slice_std": 1000 * float(np.std(times)), "frames_per_second": 1000.0 / ms,
            "seconds_per_30_slice_volume": 30 * ms / 1000.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--input_dir", required=True, type=Path)
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--latent_dim", type=int, default=None, help="Only needed for raw state_dict checkpoints.")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--mean", action="store_true",
                    help="Decode the posterior mean instead of a sample (deterministic output).")
    ap.add_argument("--no_rescale", action="store_true",
                    help="Save the raw decoder output (no per-slice rescaling to the input range).")
    ap.add_argument("--seed", type=int, default=0, help="Seed for the latent sampling.")
    ap.add_argument("--device", default=None)
    ap.add_argument("--benchmark", action="store_true", help="Also measure single-slice latency.")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    model = load_model(args.checkpoint, args.latent_dim, device)
    files = list_nifti(args.input_dir)
    if not files:
        raise SystemExit(f"No NIfTI files in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    n_slices, t0 = 0, time.time()
    for f in files:
        vol = load_volume(f)
        if vol.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
            print(f"  [skip] {f.name}: in-plane size {vol.shape[:2]} (expected {INPUT_SIZE}x{INPUT_SIZE})")
            continue
        recon = reconstruct_volume(model, vol, device, args.batch_size, sample=not args.mean)
        if not args.no_rescale:
            recon = rescale_to_input(recon, vol)
        save_like(recon, f, args.output_dir / f.name)
        n_slices += vol.shape[-1]
    info = {"checkpoint": str(args.checkpoint), "input_dir": str(args.input_dir), "n_files": len(files),
            "n_slices": n_slices, "posterior_mean": args.mean, "rescaled_to_input": not args.no_rescale, "seed": args.seed,
            "wall_time_s": round(time.time() - t0, 2)}
    if args.benchmark:
        info["benchmark"] = benchmark(model, device)
        b = info["benchmark"]
        print(f"latency: {b['ms_per_slice_mean']:.2f} ms/slice ({b['frames_per_second']:.1f} FPS) on {device}")
    write_json(info, args.output_dir / "reconstruction_info.json")
    print(f"reconstructed {n_slices} slices of {len(files)} files -> {args.output_dir}")


def save_like(recon: np.ndarray, reference: Path, out_path: Path) -> None:
    """Save ``recon`` (H, W, S) with the shape and header of the original file."""
    import nibabel as nib
    shape = nib.load(str(reference)).shape
    if int(np.prod(shape)) == recon.size:
        save_volume(recon.reshape(shape), out_path, reference)
    else:
        save_volume(recon, out_path, None)


if __name__ == "__main__":
    main()
