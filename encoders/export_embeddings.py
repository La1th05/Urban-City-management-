"""
export_embeddings.py  --  write the real [H, W, D] float32 embeddings (shared contract, section 3).

    python -m encoders.export_embeddings --ckpt outputs/mae/encoder.pt

Default: builds a city from real EuroSAT patches (known land use, commercial uses the
Industrial proxy), encodes every cell with the frozen MAE encoder, and writes
    data/embeddings_city{N}.npy   [20, 20, 64] float32, cell (i, j) = row i, column j
    data/city_seed{N}.npz         land_use [20, 20] int64 and water [20, 20] bool for that city
    data/embeddings.npy           copy of city 0 (the contract path), written only for --city-seed 0
An environment that resets with seed N must load the SAME city's files (the embeddings are
only valid for the map they were computed from).

Other options:
    --variant random       untrained encoder -> data/embeddings_random_s{seed}_city{N}.npy
    --variant handcrafted  64 fixed image features (standardized on EuroSAT train split)
                           -> data/embeddings_handcrafted_city{N}.npy
    --city synthetic       synthetic tiles instead of EuroSAT patches -> *_synthetic.npy
                           (synthetic tiles are outside the EuroSAT training distribution; plumbing only)

Load it elsewhere with:  get_embeddings("data/embeddings.npy")
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import get_settings
from encoders.city_tiles import compose_city_from_eurosat, make_land_use_map, make_synthetic_city
from encoders.datapipeline import load_eurosat_arrays, stratified_split
from encoders.handcrafted import N_FEATURES, handcrafted_features
from encoders.mae import Encoder

s = get_settings()


def cluster_check(emb: np.ndarray, land: np.ndarray, water: np.ndarray) -> tuple[float, float]:
    """Mean cosine similarity of centred embeddings: same land use versus different land use."""
    cls = np.where(water, 5, land).reshape(-1)
    e = emb.reshape(-1, emb.shape[-1]).astype(np.float64)
    e = e - e.mean(axis=0, keepdims=True)
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    sim = e @ e.T
    same = cls[:, None] == cls[None, :]
    np.fill_diagonal(same, False)
    diff = cls[:, None] != cls[None, :]
    return float(sim[same].mean()), float(sim[diff].mean())


def get_handcrafted_stats(
    images: np.ndarray,
    labels: np.ndarray,
    stats_path: Path,
    device: torch.device,
    val_frac: float = 0.1,
    seed: int = 0,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute or load per-feature mean/std over the EuroSAT train split only (no leakage)."""
    if stats_path.exists():
        saved = json.loads(stats_path.read_text(encoding="utf-8"))
        if saved.get("val_frac") == val_frac and saved.get("seed") == seed:
            mean = np.asarray(saved["mean"], dtype=np.float32)
            std = np.asarray(saved["std"], dtype=np.float32)
            if mean.shape == (N_FEATURES,) and std.shape == (N_FEATURES,):
                return mean, std

    tr, _ = stratified_split(labels, val_frac=val_frac, seed=seed)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(tr), batch_size):
            xb = torch.from_numpy(images[tr[i:i + batch_size]]).float().to(device)
            chunks.append(handcrafted_features(xb).cpu().numpy())

    all_feats = np.concatenate(chunks, axis=0).astype(np.float64)
    mean = all_feats.mean(axis=0).astype(np.float32)
    std = np.maximum(all_feats.std(axis=0), 1e-6).astype(np.float32)

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(
            {
                "source": "eurosat",
                "val_frac": val_frac,
                "seed": seed,
                "n_train": int(len(tr)),
                "mean": mean.tolist(),
                "std": std.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"computed & saved handcrafted train stats -> {stats_path}")
    return mean, std


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="outputs/mae/encoder.pt")
    ap.add_argument("--out-dir", type=str, default="data")
    ap.add_argument("--city", choices=["composed", "synthetic"], default="composed")
    ap.add_argument("--city-seed", type=int, default=0)
    ap.add_argument("--variant", choices=["ssl", "random", "handcrafted"], default="ssl")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random-init variant")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load EuroSAT once if needed for composed cities or handcrafted train-split standardization
    images = labels = None
    if args.city == "composed" or args.variant == "handcrafted":
        images, labels = load_eurosat_arrays()

    # ---- the city: land use, water mask, tiles [H, W, 3, 64, 64] in [0, 1] ----
    if args.city == "composed":
        land, water = make_land_use_map(s.H, s.W, args.city_seed)
        tiles = compose_city_from_eurosat(images, labels, land, water, seed=args.city_seed)
    else:
        print("note: synthetic tiles are outside the EuroSAT training distribution; use for plumbing only")
        city = make_synthetic_city(seed=args.city_seed)
        land, water, tiles = city["land_use"], city["water"], city["tiles"]

    x_raw = torch.from_numpy(tiles.reshape(s.H * s.W, s.C, s.T, s.T)).float()  # row-major: k = i * W + j

    if args.variant == "handcrafted":
        assert N_FEATURES == s.D, f"handcrafted dim {N_FEATURES} does not match contract D = {s.D}"
        hc_mean, hc_std = get_handcrafted_stats(
            images, labels, out / "handcrafted_stats_eurosat.json", device
        )

        def encode() -> np.ndarray:
            chunks = []
            with torch.no_grad():
                for i in range(0, len(x_raw), 200):
                    chunks.append(handcrafted_features(x_raw[i:i + 200].to(device)).float().cpu().numpy())
            feats = np.concatenate(chunks, axis=0)
            feats = (feats - hc_mean[None, :]) / hc_std[None, :]
            return feats.reshape(s.H, s.W, s.D).astype(np.float32)

    else:
        ck = torch.load(args.ckpt, map_location="cpu")
        cfg = ck["config"]
        assert cfg["dim"] == s.D, f"encoder width {cfg['dim']} does not match contract D = {s.D}"

        # normalise exactly like pretraining (EuroSAT train-split statistics)
        mean = torch.tensor(ck["norm"]["mean"], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(ck["norm"]["std"], dtype=torch.float32).view(1, 3, 1, 1)
        x = (x_raw - mean) / std

        torch.manual_seed(args.seed)
        enc = Encoder(
            img_size=cfg["img_size"],
            patch=cfg["patch"],
            in_ch=cfg["in_ch"],
            dim=cfg["dim"],
            depth=cfg["depth"],
            heads=cfg["heads"],
        )
        if args.variant == "ssl":
            enc.load_state_dict(ck["encoder"])
        enc = enc.to(device).eval()

        def encode() -> np.ndarray:
            chunks = []
            with torch.no_grad():
                for i in range(0, len(x), 200):
                    chunks.append(enc.embed(x[i:i + 200].to(device)).float().cpu())
            return torch.cat(chunks).numpy().reshape(s.H, s.W, s.D).astype(np.float32)

    emb = encode()
    assert emb.shape == (s.H, s.W, s.D) and emb.dtype == np.float32
    assert np.isfinite(emb).all(), "non-finite values in the embeddings"
    assert np.allclose(emb, encode(), atol=1e-4), "encoding is not deterministic"

    # ---- save ----
    tag = f"city{args.city_seed}" + ("_synthetic" if args.city == "synthetic" else "")
    if args.variant == "ssl":
        name = f"embeddings_{tag}.npy"
    elif args.variant == "random":
        name = f"embeddings_random_s{args.seed}_{tag}.npy"
    else:
        name = f"embeddings_handcrafted_{tag}.npy"

    np.save(out / name, emb)
    if args.variant == "ssl" and args.city == "composed" and args.city_seed == 0:
        np.save(out / "embeddings.npy", emb)
    np.savez(out / f"city_seed{args.city_seed}.npz", land_use=land, water=water)

    within, between = cluster_check(emb, land, water)
    print(f"saved {out / name}  shape {emb.shape}  dtype {emb.dtype}  ({emb.nbytes / 1024:.0f} KB)")
    print(f"embedding mean {emb.mean():.3f}  std {emb.std():.3f}")
    print(f"mean cosine similarity (centred): same land use {within:.3f} | different {between:.3f}")
    print(f"city map saved to {out / f'city_seed{args.city_seed}.npz'}")


if __name__ == "__main__":
    main()