#!/usr/bin/env python
"""Train the ResVAE on healthy pelvic MRI (optionally augmented with synthetic slices).

Usage
-----
python scripts/train.py \
    --data_dir data/healthy \
    [--synthetic_dir data/synthetic] \
    [--splits splits.json] \
    --out_dir runs/resvae_seed42 --seed 42

Outputs (in --out_dir):
    config.yaml          resolved configuration
    split.json           train / validation / synthetic files actually used
    history.csv          per-epoch train and validation losses
    checkpoints/best.pt  model with the lowest validation loss (used for inference)
    checkpoints/last.pt  model after the last epoch
    samples/             input | reconstruction | residual grids of validation slices
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uadpelvis.data import SliceAugmenter, SliceDataset, select_synthetic, train_val_split  # noqa: E402
from uadpelvis.losses import RadImageNetFeatures, UADLoss, beta_schedule  # noqa: E402
from uadpelvis.model import ResVAE  # noqa: E402
from uadpelvis.utils import (get_device, list_nifti, load_config, read_json, save_config,  # noqa: E402
                             seed_worker, set_seed, write_json)

LOG_KEYS = ("total", "reconstruction", "ssim", "kl", "perceptual")


def run_epoch(model, loader, criterion, epoch, device, optimizer=None, grad_clip=None):
    training = optimizer is not None
    model.train(training)
    sums = {k: 0.0 for k in LOG_KEYS}
    n = 0
    with torch.set_grad_enabled(training):
        for x in loader:
            x = x.to(device, non_blocking=True)
            recon, mu, logvar = model(x)
            losses = criterion(recon, x, mu, logvar, epoch)
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()
            for k in LOG_KEYS:
                sums[k] += float(losses[k].detach())
            n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def save_samples(model, dataset, path, device, n=8, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)
    x = torch.stack([dataset[i] for i in idx]).to(device)
    recon = model.reconstruct(x).cpu().numpy()[:, 0]
    x = x.cpu().numpy()[:, 0]
    fig, axes = plt.subplots(3, len(idx), figsize=(1.6 * len(idx), 5))
    axes = np.atleast_2d(axes).reshape(3, len(idx))
    for j in range(len(idx)):
        for row, (img, cmap, vmax) in enumerate([(x[j], "gray", 1), (recon[j], "gray", 1),
                                                 (np.abs(x[j] - recon[j]), "turbo", 0.5)]):
            axes[row, j].imshow(img.T, cmap=cmap, vmin=0, vmax=vmax, origin="lower")
            axes[row, j].axis("off")
    for row, name in enumerate(["input", "reconstruction", "|residual|"]):
        axes[row, 0].set_title(name, fontsize=8, loc="left")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, type=Path, help="Pre-processed healthy volumes (96x96xn).")
    ap.add_argument("--synthetic_dir", type=Path, default=None, help="Synthetic healthy slices/volumes.")
    ap.add_argument("--splits", type=Path, default=None,
                    help="JSON from make_splits.py; only its 'train' files are used.")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=None, help="YAML file overriding configs/default.yaml.")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="Config overrides, e.g. train.batch_size=16 loss.perceptual_weight=0")
    ap.add_argument("--seed", type=int, default=None, help="Overrides the config seed.")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (auto by default)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed = int(cfg["seed"])
    set_seed(seed, cfg.get("deterministic", True))
    device = get_device(args.device)
    dcfg, tcfg = cfg["data"], cfg["train"]

    if args.out_dir.exists() and (args.out_dir / "checkpoints" / "best.pt").exists():
        raise SystemExit(f"{args.out_dir} already contains a trained model; choose a new --out_dir.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, args.out_dir / "config.yaml")
    print(f"device: {device} | seed: {seed} | output: {args.out_dir}")

    # ---------------- data ----------------
    files = list_nifti(args.data_dir)
    if args.splits:
        allowed = set(read_json(args.splits)["splits"]["train"])
        files = [f for f in files if f.name in allowed]
        print(f"[splits] {len(files)} volumes of the 'train' split found in {args.data_dir}")
    if not files:
        raise SystemExit("No training volumes found.")
    train_files, val_files = train_val_split(files, dcfg["val_fraction"], seed, dcfg["patient_regex"])
    synth_files = []
    if args.synthetic_dir:
        synth_files = select_synthetic(list_nifti(args.synthetic_dir), dcfg["synthetic_fraction"], seed)
    write_json({"train": [str(f) for f in train_files], "validation": [str(f) for f in val_files],
                "synthetic": [str(f) for f in synth_files]}, args.out_dir / "split.json")
    print(f"volumes: {len(train_files)} train, {len(val_files)} validation, {len(synth_files)} synthetic files")

    augmenter = SliceAugmenter(dcfg["augmentation"], dcfg["augmentation_copies"], seed=seed)
    print("caching training data ...")
    train_ds = SliceDataset(train_files + synth_files, augmenter, skip_empty=dcfg["skip_empty_slices"])
    print("caching validation data ...")
    val_ds = SliceDataset(val_files, None, skip_empty=dcfg["skip_empty_slices"])

    gen = torch.Generator().manual_seed(seed)
    loader_kw = dict(num_workers=dcfg["num_workers"], worker_init_fn=seed_worker,
                     pin_memory=device.type == "cuda", persistent_workers=dcfg["num_workers"] > 0)
    bs = int(tcfg["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=len(train_ds) > bs,
                              generator=gen, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, **loader_kw)

    # ---------------- model / loss ----------------
    model = ResVAE(cfg["model"]["latent_dim"]).to(device)
    lcfg = cfg["loss"]
    extractor = None
    if lcfg["perceptual_weight"] > 0:
        print("loading RadImageNet ResNet-50 for the perceptual loss ...")
        extractor = RadImageNetFeatures(lcfg.get("perceptual_weights_path")).to(device)
    criterion = UADLoss(lcfg, extractor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]),
                                  weight_decay=float(tcfg["weight_decay"]))

    # ---------------- training loop ----------------
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    hist_path = args.out_dir / "history.csv"
    with open(hist_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "beta"] + [f"train_{k}" for k in LOG_KEYS]
                               + [f"val_{k}" for k in LOG_KEYS] + ["seconds"])

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(args.out_dir / "tensorboard"))
    except Exception:
        pass

    best, best_epoch, wait = float("inf"), -1, 0
    for epoch in range(int(tcfg["max_epochs"])):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, epoch, device, optimizer, tcfg["grad_clip"])
        va = run_epoch(model, val_loader, criterion, epoch, device)
        beta = beta_schedule(epoch, lcfg["beta_start"], lcfg["beta_end"], lcfg["beta_anneal_epochs"],
                             lcfg.get("beta_clamp", True))
        dt = time.time() - t0
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, beta] + [tr[k] for k in LOG_KEYS]
                                   + [va[k] for k in LOG_KEYS] + [round(dt, 1)])
        if writer:
            for k in LOG_KEYS:
                writer.add_scalars(f"loss/{k}", {"train": tr[k], "val": va[k]}, epoch + 1)

        state = {"model": model.state_dict(), "config": cfg, "epoch": epoch + 1, "val_loss": va["total"]}
        improved = va["total"] < best
        if improved:
            best, best_epoch, wait = va["total"], epoch + 1, 0
            torch.save(state, ckpt_dir / "best.pt")
        else:
            wait += 1
        torch.save(state, ckpt_dir / "last.pt")
        print(f"epoch {epoch + 1:3d} | train {tr['total']:.4f} | val {va['total']:.4f} "
              f"(rec {va['reconstruction']:.4f}, ssim {va['ssim']:.4f}, kl {va['kl']:.1f}, "
              f"perc {va['perceptual']:.4f}) | {dt:.0f}s" + ("  *best*" if improved else ""))

        every = int(tcfg.get("save_samples_every", 0) or 0)
        if every and ((epoch + 1) % every == 0 or epoch == 0):
            save_samples(model, val_ds, args.out_dir / "samples" / f"epoch_{epoch + 1:03d}.png", device)

        if wait >= int(tcfg["patience"]):
            print(f"early stopping: no improvement for {tcfg['patience']} epochs")
            break

    if writer:
        writer.close()
    print(f"best validation loss {best:.4f} at epoch {best_epoch} -> {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
