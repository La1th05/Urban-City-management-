"""
map_adapter.py  --  turn the map app's fine label grid into the agents' coarse city grid.

Input  : the app's exported grid (see export snippet in the notes), either
           map_grid.json   {"meters_per_cell": 2, "cells": [["Street", "Green", null, ...], ...]}
         or
           map_labels.npy  integer ids [h, w]  +  --legend legend.json  {"Street": 1, ...}
Output : data/map_city.npz with
         fractions  [H, W, K] float32  share of each observed class in every coarse cell
         land_use   [H, W]    int64    existing land use: 0 res, 1 commercial, 3 green, 4 mixed, -1 open
         water      [H, W]    bool     cells that are mostly water
         outside    [H, W]    bool     cells that are mostly out of bound
         street     [H, W]    bool     cells a street runs through (has a link, or >= 15% street)
         edge_index [2, E]    int64    road graph: two 4-neighbour cells are linked when a street
                                       actually crosses their shared border (width-independent)
         cell_m     float             metres per coarse cell (row direction)

Run from the project root:
    python -m encoders.map_adapter --labels map_grid.json --grid 0 0 --out data/map_city.npz --plot data/map_city.png
    (--grid 0 0 picks H, W automatically: about 400 cells (--plan-cells) with the map's own aspect ratio;
     --grid 20 20 forces 20 x 20, which makes cells non-square on a wide map)

Imported maps have no satellite tiles, so they carry NO MAE embeddings: agents use the
class-fraction channels (embedding_source = none). Say so in the report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# observed channels (order is part of the contract once agreed)
CHANNELS = ["street", "green", "house", "building", "commercial", "water", "terrain", "outside"]
STREET, GREEN, HOUSE, BUILDING, COMMERCIAL, WATER, TERRAIN, OUTSIDE = range(8)

# app label names (lower-cased) -> channel. Add aliases here when the app gets new labels.
NAME_TO_CHANNEL = {
    "street": STREET, "road": STREET, "streets": STREET,
    "green": GREEN, "park": GREEN, "grass": GREEN, "forest": GREEN,
    "house": HOUSE, "houses": HOUSE, "residential": HOUSE,
    "building": BUILDING, "buildings": BUILDING, "built": BUILDING,
    "commercial": COMMERCIAL, "shop": COMMERCIAL, "retail": COMMERCIAL,
    "water": WATER, "river": WATER, "lake": WATER,
    "terrain": TERRAIN, "land": TERRAIN, "empty": TERRAIN,
    "out of bound": OUTSIDE, "out_of_bound": OUTSIDE, "outside": OUTSIDE, "out": OUTSIDE,
}

# zoning ids shared with the contract: 0 residential, 1 commercial, 2 industrial, 3 green, 4 mixed.
# ASSUMPTION to confirm with the app owner: 'Building' (generic) is treated as mixed.
ZONE_OF_CHANNEL = {HOUSE: 0, COMMERCIAL: 1, GREEN: 3, BUILDING: 4}


def names_to_channels(cells) -> np.ndarray:
    """Rows of label names (None = unpainted = terrain) -> [h, w] channel ids; fail loudly on unknown names."""
    h, w = len(cells), len(cells[0])
    out = np.zeros((h, w), dtype=np.int64)
    for r, row in enumerate(cells):
        assert len(row) == w, "ragged grid"
        for c, name in enumerate(row):
            key = "terrain" if name is None else str(name).strip().lower()
            if key not in NAME_TO_CHANNEL:
                raise ValueError(f"label {name!r} is not in NAME_TO_CHANNEL; add an alias")
            out[r, c] = NAME_TO_CHANNEL[key]
    return out


def ids_to_channels(ids: np.ndarray, legend: dict) -> np.ndarray:
    lut = {}
    for name, cid in legend.items():
        key = name.strip().lower()
        if key not in NAME_TO_CHANNEL:
            raise ValueError(f"legend class {name!r} is not in NAME_TO_CHANNEL; add an alias")
        lut[int(cid)] = NAME_TO_CHANNEL[key]
    unknown = set(np.unique(ids).tolist()) - set(lut)
    if unknown:
        raise ValueError(f"ids {sorted(unknown)} appear in the grid but not in the legend")
    out = np.zeros(ids.shape, dtype=np.int64)
    for cid, ch in lut.items():
        out[ids == cid] = ch
    return out


def coarsen(ch: np.ndarray, H: int, W: int) -> np.ndarray:
    """[h, w] channel ids -> [H, W, K] fractions (every fine cell counted once)."""
    h, w = ch.shape
    assert H <= h and W <= w, "coarse grid cannot be finer than the app grid"
    rb = (np.arange(h) * H) // h
    cb = (np.arange(w) * W) // w
    onehot = np.eye(len(CHANNELS), dtype=np.float32)[ch]            # [h, w, K]
    sums = np.zeros((H, W, len(CHANNELS)), dtype=np.float32)
    np.add.at(sums, (rb[:, None], cb[None, :]), onehot)
    counts = sums.sum(axis=-1, keepdims=True)
    return (sums / np.maximum(counts, 1.0)).astype(np.float32)


def derive(frac: np.ndarray, street_thr: float = 0.15, zone_thr: float = 0.4):
    """Masks, existing land use and street cells. All thresholds are proposals: tune and document them."""
    outside = frac[..., OUTSIDE] > 0.5
    water = (frac[..., WATER] > 0.5) & ~outside
    chans = list(ZONE_OF_CHANNEL)
    cand = np.stack([frac[..., c] for c in chans], axis=-1)
    zone_ids = np.array([ZONE_OF_CHANNEL[c] for c in chans], dtype=np.int64)
    land_use = np.where(cand.max(-1) >= zone_thr, zone_ids[cand.argmax(-1)], -1).astype(np.int64)
    land_use[outside | water] = -1
    street = (frac[..., STREET] >= street_thr) & ~outside & ~water
    return outside, water, land_use, street


def remove_specks(ch: np.ndarray, min_cells: int = 0) -> np.ndarray:
    """Street blobs smaller than min_cells app cells are JPEG / anti-aliasing specks -> terrain.

    Default size: 4 cells, or 1 per 10,000 app cells on bigger grids (9 on a 300 x 300 grid).
    Real streets are long connected strokes, so they are never this small."""
    h, w = ch.shape
    min_cells = min_cells or max(4, (h * w) // 10000)
    street = ch == STREET
    seen = np.zeros_like(street)
    out = ch.copy()
    for r0, c0 in np.argwhere(street):
        if seen[r0, c0]:
            continue
        comp, stack = [], [(r0, c0)]
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            comp.append((r, c))
            for a, b in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= a < h and 0 <= b < w and street[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        if len(comp) < min_cells:
            rr, cc = zip(*comp)
            out[list(rr), list(cc)] = TERRAIN
    return out


def street_links(ch: np.ndarray, H: int, W: int, blocked: np.ndarray) -> np.ndarray:
    """edge_index [2, E] (both directions): coarse cells A and B are linked when some street app
    cell in A touches a street app cell in B across their shared border. A one-cell-wide road
    links its cells exactly like a wide one, unlike a share threshold. Links into blocked
    (water / outside) cells are dropped."""
    h, w = ch.shape
    rb = (np.arange(h) * H) // h
    cb = (np.arange(w) * W) // w
    s = ch == STREET
    pairs = set()
    for c in np.flatnonzero(cb[1:] != cb[:-1]) + 1:          # vertical borders
        for R in np.unique(rb[np.flatnonzero(s[:, c - 1] & s[:, c])]):
            pairs.add((R * W + cb[c - 1], R * W + cb[c]))
    for r in np.flatnonzero(rb[1:] != rb[:-1]) + 1:          # horizontal borders
        for C in np.unique(cb[np.flatnonzero(s[r - 1, :] & s[r, :])]):
            pairs.add((rb[r - 1] * W + C, rb[r] * W + C))
    flat = blocked.ravel()
    pairs = sorted(p for p in pairs if not flat[p[0]] and not flat[p[1]])
    if not pairs:
        return np.zeros((2, 0), dtype=np.int64)
    a, b = np.array(pairs, dtype=np.int64).T
    return np.stack([np.concatenate([a, b]), np.concatenate([b, a])])


def street_graph(street: np.ndarray) -> np.ndarray:
    """Old rule, kept for comparison: link 4-neighbouring cells that both pass the share threshold."""
    """edge_index [2, E] between 4-neighbouring street cells, flat index k = i * W + j, both directions."""
    H, W = street.shape
    idx = np.arange(H * W).reshape(H, W)
    src, dst = [], []
    for a, b, m in ((idx[:, :-1], idx[:, 1:], street[:, :-1] & street[:, 1:]),
                    (idx[:-1, :], idx[1:, :], street[:-1, :] & street[1:, :])):
        src.append(a[m]); dst.append(b[m])
    s, d = np.concatenate(src), np.concatenate(dst)
    return np.stack([np.concatenate([s, d]), np.concatenate([d, s])]).astype(np.int64)


def plan_grid(h: int, w: int, cells: int = 400) -> tuple[int, int]:
    """Planning grid (H, W) for an h x w app grid: about `cells` cells with the map's aspect ratio,
    so each planning cell covers a square-ish block of app cells (300 x 200 app -> 24 x 16)."""
    cells = max(16, int(cells))
    W = max(4, min(w, int(round((cells * w / h) ** 0.5))))
    H = max(4, min(h, int(round(W * h / w))))  # from the aspect ratio, so blocks stay square
    return H, W


def block_index(h: int, w: int, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of the planning cell each app cell belongs to (the same bins as coarsen)."""
    return (np.arange(h) * H) // h, (np.arange(w) * W) // w


# Zoning id -> app label, for painting a plan back onto the app grid. Mirrors main.py's
# map_land_use_name_to_canvas_label: industrial -> Building, mixed -> Commercial.
PLAN_TO_APP_LABEL = ["House", "Commercial", "Building", "Green", "Commercial"]
KEEP_CHANNELS = (STREET, WATER, OUTSIDE)


def paint_plan(ch: np.ndarray, plan: np.ndarray, blocked: np.ndarray) -> np.ndarray:
    """Plan on the planning grid -> zoning id per app cell [h, w].

    Every app cell takes its block's zone, except streets, water and out-of-bound cells, and
    every cell of a blocked (water / outside) block: those keep their imported label (-1)."""
    h, w = ch.shape
    H, W = plan.shape
    rb, cb = block_index(h, w, H, W)
    zone = np.asarray(plan, np.int64)[rb[:, None], cb[None, :]].copy()
    keep = np.isin(ch, KEEP_CHANNELS) | np.asarray(blocked, bool)[rb[:, None], cb[None, :]]
    zone[keep | (zone < 0) | (zone > 4)] = -1
    return zone


def painted_cells(cells, plan: np.ndarray, blocked: np.ndarray) -> list[list]:
    """App grid (label names) with the plan painted in: same size as the imported grid."""
    zone = paint_plan(names_to_channels(cells), plan, blocked)
    return [[PLAN_TO_APP_LABEL[z] if z >= 0 else cells[r][c] for c, z in enumerate(row)]
            for r, row in enumerate(zone.tolist())]


def adapt(ch: np.ndarray, fine_cell_m: float, H: int, W: int) -> dict:
    ch = remove_specks(ch)
    frac = coarsen(ch, H, W)
    outside, water, land_use, street = derive(frac)
    edge_index = street_links(ch, H, W, outside | water)
    linked = np.zeros(H * W, dtype=bool)
    linked[edge_index.ravel()] = True
    street = street | linked.reshape(H, W)
    return {
        "fractions": frac, "land_use": land_use, "water": water, "outside": outside,
        "street": street, "edge_index": edge_index,
        "cell_m": np.float32(fine_cell_m * ch.shape[0] / H),
        "fine_shape": np.array(ch.shape, dtype=np.int64),
    }


def load_input(labels_path: str, legend_path: str = ""):
    """Returns (channel grid [h, w], metres per fine cell or None)."""
    p = Path(labels_path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text())
        cells = data["cells"] if isinstance(data, dict) else data
        mpp = data.get("meters_per_cell") if isinstance(data, dict) else None
        return names_to_channels(cells), mpp
    if not legend_path:
        raise ValueError("an .npy label file needs --legend legend.json")
    return ids_to_channels(np.load(p), json.loads(Path(legend_path).read_text())), None


def save_plot(city: dict, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    lu = city["land_use"]
    shown = np.zeros(lu.shape, dtype=float)          # 0 open / unassigned
    shown[lu == 0] = 1                               # residential
    shown[lu == 1] = 2                               # commercial
    shown[lu == 4] = 3                               # mixed (generic building)
    shown[lu == 3] = 4                               # green
    shown[city["water"]] = 5                         # water
    shown[city["outside"]] = np.nan                  # out of bound
    cmap = ListedColormap(["#bbbbbb", "#e8b23a", "#7d5bbe", "#d3543c", "#2e9e4f", "#3a7bd5"]).with_extremes(bad="#111111")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    ax[0].imshow(shown, cmap=cmap, vmin=0, vmax=5)
    ax[0].set_title("existing land use (open, res, commercial, mixed, green, water)", fontsize=8)
    ax[1].imshow(city["fractions"][..., STREET], cmap="gray_r"); ax[1].set_title("street fraction", fontsize=8)
    built = city["fractions"][..., [HOUSE, BUILDING, COMMERCIAL]].sum(-1)
    ax[2].imshow(built, cmap="gray_r"); ax[2].set_title("built-up fraction", fontsize=8)
    for a in ax:
        a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="map_grid.json from the app, or a .npy of class ids")
    ap.add_argument("--legend", default="", help=".json {class name: id}, only for .npy input")
    ap.add_argument("--fine-cell-m", type=float, default=0.0, help="metres per app cell (overrides the JSON value)")
    ap.add_argument("--grid", type=int, nargs=2, default=[20, 20], metavar=("H", "W"),
                    help="coarse grid; 0 0 = automatic (--plan-cells cells, same aspect ratio)")
    ap.add_argument("--plan-cells", type=int, default=400, help="planning cells for --grid 0 0")
    ap.add_argument("--out", default="data/map_city.npz")
    ap.add_argument("--plot", default="")
    args = ap.parse_args()

    ch, mpp = load_input(args.labels, args.legend)
    fine_m = args.fine_cell_m or mpp
    if not fine_m:
        raise ValueError("metres per app cell unknown: put meters_per_cell in the JSON or pass --fine-cell-m")
    h, w = ch.shape
    H, W = args.grid
    if H == 0 or W == 0:
        H, W = plan_grid(h, w, args.plan_cells)
    city = adapt(ch, float(fine_m), H, W)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **city)
    f = city["fractions"]
    print(f"app grid {h} x {w} at {fine_m} m  ->  coarse grid {H} x {W}  ({city['cell_m']:.0f} m per coarse cell, row direction)")
    print("mean share per channel:", {c: round(float(f[..., i].mean()), 3) for i, c in enumerate(CHANNELS)})
    print(f"outside cells {int(city['outside'].sum())} | water cells {int(city['water'].sum())} | "
          f"street cells {int(city['street'].sum())} | street links {city['edge_index'].shape[1]}")
    names = {0: "residential", 1: "commercial", 3: "green", 4: "mixed"}
    print("existing land use:", {n: int((city['land_use'] == i).sum()) for i, n in names.items()},
          "| open", int((city['land_use'] == -1).sum()))
    print(f"saved {args.out}")
    if args.plot:
        save_plot(city, args.plot)
        print(f"saved {args.plot}")


if __name__ == "__main__":
    main()