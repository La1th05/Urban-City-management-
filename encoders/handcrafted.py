"""
handcrafted.py  --  64 fixed, non-learned image features per tile (ablation baseline).

    handcrafted_features(x) : [B, 3, 64, 64] raw RGB in [0, 1]  ->  [B, 64]

Input must be RAW pixel values in [0, 1], not the normalised tensors the data
loader returns (undo the normalisation first: x * std + mean).

Feature groups (64 in total):
    20  per-channel mean, std, p10, p50, p90 (15) + the same five for gray (5)
     3  excess-green vegetation index 2g - r - b: mean, std, fraction > 0
     2  water-like index b - (r + g) / 2: mean, std
     4  Sobel gradient magnitude: mean, std, p90, fraction above a threshold
     8  gradient orientation histogram (magnitude weighted, unsigned)
     1  Laplacian variance
     8  radial FFT energy fractions (coarse to fine texture)
     6  8x8 block heterogeneity: std of block means (3), mean of block stds (3)
     4  mean gray of the four quadrants
     3  channel correlations (r-g, g-b, r-b)
     3  per-channel skewness
     2  mean |gx|, mean |gy|
Used as the 'handcrafted features' encoder in the SSL vs random-init vs handcrafted ablation.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

N_FEATURES = 64

_SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
_SOBEL_Y = _SOBEL_X.transpose(2, 3).contiguous()
_LAPLACE = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)


def _radial_onehot(size: int, n_bins: int, device) -> torch.Tensor:
    """[size*size, n_bins] one-hot of each frequency's radial bin (0 to 0.5 cycles/pixel)."""
    f = torch.fft.fftfreq(size, device=device)
    r = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    idx = (r / 0.5 * n_bins).long().clamp(0, n_bins - 1).reshape(-1)
    return F.one_hot(idx, n_bins).float()


@torch.no_grad()
def handcrafted_features(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 4 and x.shape[1] == 3 and x.shape[2] == x.shape[3], "expected [B, 3, S, S]"
    x = x.float()
    B, _, S, _ = x.shape
    assert S % 8 == 0
    dev = x.device
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b          # [B, S, S]
    flat = x.reshape(B, 3, -1)                         # [B, 3, N]
    gflat = gray.reshape(B, -1)                        # [B, N]
    qs = torch.tensor([0.1, 0.5, 0.9], device=dev)
    feats = []

    def add(t: torch.Tensor):
        feats.append(t.reshape(B, -1))

    # per-channel and gray intensity statistics (20)
    q = torch.quantile(flat, qs, dim=-1)               # [3, B, 3]
    add(flat.mean(-1)); add(flat.std(-1)); add(q[0]); add(q[1]); add(q[2])
    qg = torch.quantile(gflat, qs, dim=-1)             # [3, B]
    add(gflat.mean(-1)); add(gflat.std(-1)); add(qg[0]); add(qg[1]); add(qg[2])

    # vegetation and water-like indices (5)
    exg = (2 * g - r - b).reshape(B, -1)
    add(exg.mean(-1)); add(exg.std(-1)); add((exg > 0).float().mean(-1))
    wi = (b - 0.5 * (r + g)).reshape(B, -1)
    add(wi.mean(-1)); add(wi.std(-1))

    # gradients (4 + 8 + 2) and Laplacian (1)
    g4 = gray.unsqueeze(1)
    gx = F.conv2d(g4, _SOBEL_X.to(dev))[:, 0]          # [B, S-2, S-2]
    gy = F.conv2d(g4, _SOBEL_Y.to(dev))[:, 0]
    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-12).reshape(B, -1)
    add(mag.mean(-1)); add(mag.std(-1)); add(torch.quantile(mag, 0.9, dim=-1))
    add((mag > 0.05).float().mean(-1))
    ang = torch.atan2(gy, gx).reshape(B, -1) % math.pi            # unsigned orientation in [0, pi)
    bins = (ang / math.pi * 8).long().clamp(0, 7)
    hist = (F.one_hot(bins, 8).float() * mag.unsqueeze(-1)).sum(1)  # [B, 8]
    add(hist / (hist.sum(1, keepdim=True) + 1e-6))
    lap = F.conv2d(g4, _LAPLACE.to(dev))[:, 0].reshape(B, -1)
    add(lap.var(-1))
    add(gx.abs().reshape(B, -1).mean(-1)); add(gy.abs().reshape(B, -1).mean(-1))

    # radial FFT energy (8)
    g0 = gray - gray.mean(dim=(1, 2), keepdim=True)
    power = torch.fft.fft2(g0).abs() ** 2
    pf = power.reshape(B, -1) @ _radial_onehot(S, 8, dev)         # [B, 8]
    add(pf / (pf.sum(1, keepdim=True) + 1e-9))

    # block heterogeneity (6)
    blk = S // 8
    xb = x.reshape(B, 3, 8, blk, 8, blk)
    add(xb.mean(dim=(3, 5)).reshape(B, 3, -1).std(-1))
    add(xb.std(dim=(3, 5)).reshape(B, 3, -1).mean(-1))

    # quadrants (4)
    h = S // 2
    for sl in (gray[:, :h, :h], gray[:, :h, h:], gray[:, h:, :h], gray[:, h:, h:]):
        add(sl.mean(dim=(1, 2)))

    # channel correlations (3) and skewness (3)
    xc = flat - flat.mean(-1, keepdim=True)
    z = xc / (xc.std(-1, keepdim=True) + 1e-6)
    for a, c in ((0, 1), (1, 2), (0, 2)):
        add((z[:, a] * z[:, c]).mean(-1))
    add((z ** 3).mean(-1))

    out = torch.cat(feats, dim=1)
    assert out.shape[1] == N_FEATURES, f"expected {N_FEATURES} features, got {out.shape[1]}"
    return torch.nan_to_num(out)