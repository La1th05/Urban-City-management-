"""Generate t-SNE visualization of pretrained MAE embeddings on the EuroSAT validation split.

Run from the project root:
    python -m encoders.plot_tsne --ckpt outputs/mae/encoder.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

from common import get_settings
from encoders.datapipeline import load_eurosat_arrays, stratified_split
from encoders.mae import Encoder

GROUP_MAP = {
    "Residential": "residential",
    "Industrial": "industrial",
    "Highway": "mixed (Highway)",
    "River": "water",
    "SeaLake": "water",
    "Forest": "green",
    "AnnualCrop": "green",
    "PermanentCrop": "green",
    "HerbaceousVegetation": "green",
    "Pasture": "green",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("outputs/mae/encoder.pt"))
    ap.add_argument("--out", type=Path, default=Path("outputs/mae/figures/tsne_val_ssl.png"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perplexity", type=float, default=30.0)
    args = ap.parse_args()

    s = get_settings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    images, labels = load_eurosat_arrays()
    _, va = stratified_split(labels, val_frac=0.1, seed=0)
    val_imgs = torch.from_numpy(images[va]).float()
    val_labels = labels[va]

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["config"]
    mean = torch.tensor(ck["norm"]["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(ck["norm"]["std"], dtype=torch.float32).view(1, 3, 1, 1)
    x = (val_imgs - mean) / std

    enc = Encoder(
        img_size=cfg["img_size"],
        patch=cfg["patch"],
        in_ch=cfg["in_ch"],
        dim=cfg["dim"],
        depth=cfg["depth"],
        heads=cfg["heads"],
    )
    enc.load_state_dict(ck["encoder"])
    enc = enc.to(device).eval()

    chunks = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            chunks.append(enc.embed(x[i:i + 256].to(device)).float().cpu().numpy())
    emb = np.concatenate(chunks, axis=0)

    print(f"running t-SNE on {emb.shape[0]} validation embeddings (dim={emb.shape[1]})...")
    coords = TSNE(
        n_components=2,
        perplexity=args.perplexity,
        init="pca",
        learning_rate="auto",
        random_state=args.seed,
    ).fit_transform(emb)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=160)

    # Panel 1: 10 EuroSAT classes
    cmap10 = plt.get_cmap("tab10")
    for cid, cname in enumerate(s.EUROSAT_CLASSES):
        mask = val_labels == cid
        axes[0].scatter(
            coords[mask, 0], coords[mask, 1],
            s=9, alpha=0.7, color=cmap10(cid), label=cname,
        )
    axes[0].set_title("Validation Embeddings (10 EuroSAT Classes)")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].legend(markerscale=2.2, fontsize=8, frameon=True, loc="best")

    # Panel 2: 5 zoning-style groups
    group_names = ["residential", "industrial", "green", "mixed (Highway)", "water"]
    group_colors = ["#e41a1c", "#ff7f00", "#4daf4a", "#984ea3", "#377eb8"]
    val_groups = np.array([GROUP_MAP[s.EUROSAT_CLASSES[c]] for c in val_labels])
    for gname, gcolor in zip(group_names, group_colors):
        mask = val_groups == gname
        axes[1].scatter(
            coords[mask, 0], coords[mask, 1],
            s=9, alpha=0.7, color=gcolor, label=gname,
        )
    axes[1].set_title("Validation Embeddings (5 Zoning Groups)")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    axes[1].legend(markerscale=2.2, fontsize=9, frameon=True, loc="best")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()