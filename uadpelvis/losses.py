"""Training objective (Eq. 1 of the paper)

    L = L_rec + w_ssim * (1 - SSIM) + beta(epoch) * KL + w_perc * L_perceptual

* ``L_rec``         pixel loss (L1 as used for the paper, MSE optional)
* ``SSIM``          structural similarity between input and reconstruction
* ``KL``            KL divergence to N(0, I), summed over latent dims, batch mean
* ``beta(epoch)``   linear annealing from beta_start to beta_end over
                    ``beta_anneal_epochs`` epochs
* ``L_perceptual``  L1 distance between features of a ResNet-50 pre-trained on
                    RadImageNet (first two residual stages, weights 0.3 / 0.15)
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity

RADIMAGENET_REPO = "Lab-Rasool/RadImageNet"
RADIMAGENET_FILE = "ResNet50.pt"


# ----------------------------------------------------------------------------
# KL / beta schedule
# ----------------------------------------------------------------------------

def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    return kl.flatten(1).sum(dim=1).mean()


def beta_schedule(epoch: int, beta_start: float, beta_end: float, anneal_epochs: int,
                  clamp: bool = True) -> float:
    progress = epoch / float(max(1, anneal_epochs))
    if clamp:
        progress = min(1.0, progress)
    return beta_start + (beta_end - beta_start) * progress


# ----------------------------------------------------------------------------
# SSIM
# ----------------------------------------------------------------------------

def ssim_skimage(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean SSIM computed with scikit-image on CPU.

    NOTE: this value is *not differentiable* (it is computed on detached numpy
    arrays), i.e. it is reported and enters the validation loss used for early
    stopping, but it does not produce gradients. This reproduces the behaviour
    of the code used to train the model of the paper.
    """
    r = recon.detach().float().cpu().numpy()
    t = target.detach().float().cpu().numpy()
    vals = []
    for i in range(r.shape[0]):
        data_range = float(t[i, 0].max() - t[i, 0].min()) + 1e-7
        vals.append(structural_similarity(r[i, 0], t[i, 0], data_range=data_range))
    return torch.tensor(float(np.mean(vals)), device=recon.device)


def _gaussian_window(size: int = 7, sigma: float = 1.5, device=None, dtype=None) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_torch(recon: torch.Tensor, target: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """Differentiable SSIM (Gaussian window), per-image data range of ``target``."""
    w = _gaussian_window(window_size, device=recon.device, dtype=recon.dtype)
    pad = window_size // 2
    t_flat = target.flatten(1)
    data_range = (t_flat.max(dim=1).values - t_flat.min(dim=1).values).view(-1, 1, 1, 1) + 1e-7
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_x = F.conv2d(recon, w, padding=pad)
    mu_y = F.conv2d(target, w, padding=pad)
    sxx = F.conv2d(recon * recon, w, padding=pad) - mu_x ** 2
    syy = F.conv2d(target * target, w, padding=pad) - mu_y ** 2
    sxy = F.conv2d(recon * target, w, padding=pad) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return ssim_map.mean()


# ----------------------------------------------------------------------------
# RadImageNet perceptual loss
# ----------------------------------------------------------------------------

def _radimagenet_to_torchvision(state: dict) -> "OrderedDict[str, torch.Tensor]":
    """Map RadImageNet ``backbone.<idx>.*`` keys to torchvision ResNet-50 names."""
    index_map = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3", "7": "layer4"}
    out = OrderedDict()
    for k, v in state.items():
        if k.startswith("backbone."):
            parts = k.split(".")
            if parts[1] in index_map:
                out[".".join([index_map[parts[1]]] + parts[2:])] = v
        elif k.split(".")[0] in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"):
            out[k] = v  # already torchvision naming
    return out


def load_radimagenet_resnet50(weights_path: Optional[str] = None):
    """torchvision ResNet-50 initialised with RadImageNet weights.

    If ``weights_path`` is None the weights are downloaded from the Hugging Face
    hub (``Lab-Rasool/RadImageNet``, file ``ResNet50.pt``).
    """
    import torchvision.models as tvm

    if weights_path is None:
        from huggingface_hub import hf_hub_download
        weights_path = hf_hub_download(repo_id=RADIMAGENET_REPO, filename=RADIMAGENET_FILE)

    try:
        obj = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception:  # full pickled module
        obj = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = obj.state_dict() if isinstance(obj, nn.Module) else obj
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    mapped = _radimagenet_to_torchvision(state)
    resnet = tvm.resnet50(weights=None)
    missing, _ = resnet.load_state_dict(mapped, strict=False)
    needed = [k for k in missing if k.split(".")[0] in ("conv1", "bn1", "layer1", "layer2")]
    if needed:
        raise RuntimeError(f"RadImageNet weights at {weights_path} are missing {len(needed)} "
                           f"tensors required for the perceptual loss, e.g. {needed[:3]}")
    return resnet


class RadImageNetFeatures(nn.Module):
    """Frozen ResNet-50 (RadImageNet) returning layer1 and layer2 feature maps.

    Grey-scale input in [0, 1] is replicated to 3 channels, resized to 256 x 256,
    centre-cropped to 224 x 224 and ImageNet-normalised.
    """

    def __init__(self, weights_path: Optional[str] = None):
        super().__init__()
        r = load_radimagenet_resnet50(weights_path)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2 = r.layer1, r.layer2
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval()

    def train(self, mode: bool = True):  # always stay in eval mode (frozen BN statistics)
        return super().train(False)

    def forward(self, x: torch.Tensor):
        x = x.repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        x = x[:, :, 16:-16, 16:-16]
        x = (x - self.mean) / self.std
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        return [f1, f2]


def perceptual_loss(recon: torch.Tensor, target: torch.Tensor, extractor: nn.Module,
                    layer_weights: Sequence[float] = (0.3, 0.15)) -> torch.Tensor:
    loss = recon.new_zeros(())
    for w, fr, ft in zip(layer_weights, extractor(recon), extractor(target)):
        loss = loss + w * F.l1_loss(fr, ft)
    return loss


# ----------------------------------------------------------------------------
# Full objective
# ----------------------------------------------------------------------------

class UADLoss(nn.Module):
    def __init__(self, cfg: dict, perceptual_extractor: Optional[nn.Module] = None):
        super().__init__()
        self.cfg = cfg
        self.extractor = perceptual_extractor
        if cfg["reconstruction"] not in ("l1", "mse"):
            raise ValueError("loss.reconstruction must be 'l1' or 'mse'")
        if cfg["ssim_backend"] not in ("skimage", "torch"):
            raise ValueError("loss.ssim_backend must be 'skimage' or 'torch'")

    def forward(self, recon, target, mu, logvar, epoch: int) -> Dict[str, torch.Tensor]:
        c = self.cfg
        rec = F.l1_loss(recon, target) if c["reconstruction"] == "l1" else F.mse_loss(recon, target)
        ssim_val = ssim_skimage(recon, target) if c["ssim_backend"] == "skimage" else ssim_torch(recon, target)
        ssim_loss = 1.0 - ssim_val
        kl = kl_divergence(mu, logvar)
        beta = beta_schedule(epoch, c["beta_start"], c["beta_end"], c["beta_anneal_epochs"], c.get("beta_clamp", True))
        if self.extractor is not None and c["perceptual_weight"] > 0:
            perc = perceptual_loss(recon, target, self.extractor, c["perceptual_layer_weights"])
        else:
            perc = recon.new_zeros(())
        total = rec + c["ssim_weight"] * ssim_loss + beta * kl + c["perceptual_weight"] * perc
        return {"total": total, "reconstruction": rec, "ssim": ssim_loss, "kl": kl,
                "perceptual": perc, "beta": torch.tensor(beta)}
