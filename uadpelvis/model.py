"""Residual Variational Autoencoder (ResVAE) used for unsupervised anomaly detection.

Architecture (Fig. 3 of the paper):

* Encoder: four residual blocks (1 -> 32 -> 64 -> 128 -> 256 channels), each
  followed by bilinear downsampling by a factor of 2 (96 -> 48 -> 24 -> 12 -> 6).
  Two linear heads map the flattened 256 x 6 x 6 feature map to the mean
  ``mu(x)`` and log-variance ``logvar(x)`` of a 256-dimensional latent space.
* Decoder: a linear layer maps ``z`` back to 256 x 6 x 6, followed by four
  (bilinear x2 upsampling -> residual block) stages (256 -> 128 -> 64 -> 32 -> 1).

The model expects single-channel 96 x 96 inputs scaled to [0, 1].

Checkpoints written by ``scripts/train.py`` are loaded with :func:`load_model`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_SIZE = 96          # spatial size of the 2D input slices
BOTTLENECK_SIZE = 6      # INPUT_SIZE / 2**4
BOTTLENECK_CHANNELS = 256


class ResidualBlock(nn.Module):
    """conv-BN-conv-BN with a 3x3 convolutional shortcut and a LeakyReLU output."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.lrelu = nn.LeakyReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = self.bn1(self.conv1(x))
        x = self.bn2(self.conv2(x))
        return self.lrelu(x + residual)


class VAEEncoder(nn.Module):
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.resblock1 = ResidualBlock(1, 32)
        self.resblock2 = ResidualBlock(32, 64)
        self.resblock3 = ResidualBlock(64, 128)
        self.resblock4 = ResidualBlock(128, BOTTLENECK_CHANNELS)
        flat = BOTTLENECK_CHANNELS * BOTTLENECK_SIZE * BOTTLENECK_SIZE
        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)

    @staticmethod
    def _down(x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor):
        features = []
        for block in (self.resblock1, self.resblock2, self.resblock3, self.resblock4):
            x = block(x)
            features.append(x)
            x = self._down(x)
        x = x.flatten(start_dim=1)
        return self.fc_mu(x), self.fc_logvar(x), features


class VAEDecoder(nn.Module):
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.fc = nn.Linear(latent_dim, BOTTLENECK_CHANNELS * BOTTLENECK_SIZE * BOTTLENECK_SIZE)
        self.resdeblock1 = ResidualBlock(256, 128)
        self.resdeblock2 = ResidualBlock(128, 64)
        self.resdeblock3 = ResidualBlock(64, 32)
        self.resdeblock4 = ResidualBlock(32, 1)

    @staticmethod
    def _up(x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, z: torch.Tensor):
        features = []
        x = self.fc(z).view(z.size(0), BOTTLENECK_CHANNELS, BOTTLENECK_SIZE, BOTTLENECK_SIZE)
        for block in (self.resdeblock1, self.resdeblock2, self.resdeblock3, self.resdeblock4):
            x = self._up(x)
            features.append(x)
            x = block(x)
        return x, features


class ResVAE(nn.Module):
    """Residual VAE. ``forward`` returns ``(reconstruction, mu, logvar)``."""

    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = VAEEncoder(latent_dim)
        self.decoder = VAEDecoder(latent_dim)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar, _ = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon, _ = self.decoder(z)
        return recon, mu, logvar

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        """Single-pass reconstruction used at inference time.

        ``sample=True`` (default) draws ``z`` via the reparameterisation trick,
        exactly like the forward pass used for the paper's results.
        ``sample=False`` decodes the posterior mean ``mu`` (deterministic output).
        """
        mu, logvar, _ = self.encoder(x)
        z = self.reparameterize(mu, logvar) if sample else mu
        recon, _ = self.decoder(z)
        return recon


# Keys of an unused stem convolution that exist in checkpoints of the original
# research code; they are ignored when loading.
_LEGACY_UNUSED_PREFIXES = ("encoder.conv1.",)


def _extract_state_dict(obj) -> dict:
    if isinstance(obj, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        return obj
    if isinstance(obj, nn.Module):
        return obj.state_dict()
    raise TypeError(f"Unsupported checkpoint content: {type(obj)}")


def load_model(checkpoint: Union[str, Path], latent_dim: int | None = None,
               device: Union[str, torch.device] = "cpu") -> ResVAE:
    """Load a ResVAE from a checkpoint written by ``scripts/train.py`` or from a
    plain ``state_dict`` file."""
    obj = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if latent_dim is None:
        latent_dim = (obj.get("config", {}).get("model", {}).get("latent_dim")
                      if isinstance(obj, dict) else None) or 256
    state = _extract_state_dict(obj)
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
             for k, v in state.items()}
    state = {k: v for k, v in state.items() if not k.startswith(_LEGACY_UNUSED_PREFIXES)}
    model = ResVAE(latent_dim=latent_dim)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


if __name__ == "__main__":
    m = ResVAE(256)
    n_params = sum(p.numel() for p in m.parameters())
    out, mu, logvar = m(torch.randn(2, 1, INPUT_SIZE, INPUT_SIZE))
    print(f"ResVAE: {n_params / 1e6:.2f} M parameters, output {tuple(out.shape)}, latent {tuple(mu.shape)}")
