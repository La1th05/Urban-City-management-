"""All figures for one map. Static PNGs, one consistent style."""

from __future__ import annotations

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from encoders.map_adapter import CHANNELS, STREET

# App label colours (main.py COLORS), in map_adapter CHANNELS order.
APP_COLORS = {"street": "#6b6b6b", "green": "#2e9e4f", "house": "#e8b23a", "building": "#d3543c",
              "commercial": "#7d5bbe", "water": "#3a7bd5", "terrain": "#8a6f4d", "outside": "#111111"}
# Zoning ids 0..4 (residential, commercial, industrial, green, mixed), then water, then open/unassigned.
ZONES = ["Residential", "Commercial", "Industrial", "Green", "Mixed"]
ZONE_COLORS = ["#e8b23a", "#7d5bbe", "#8a8f98", "#2e9e4f", "#d3543c"]
WATER, OPEN, OUTSIDE = "#3a7bd5", "#ece9e2", "#2b2b2b"

INK, MUTED, GRID = "#1e2a23", "#5f6b65", "#e3e6e4"
MLP, GNN, BASE, REF = "#2e9e4f", "#7d5bbe", "#b8bec4", "#3b3f45"
POLICY_STYLE = {  # label, colour
    "anneal": ("Simulated annealing", REF), "mlp": ("PPO MLP", MLP), "gnn": ("PPO GNN", GNN),
    "rule": ("Rule-based", BASE), "random": ("Random", BASE), "optimum": ("Exact optimum", REF),
    "greedy": ("Greedy", BASE), "shortest": ("Shortest-path", BASE),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False,
})


def _save(fig, path, note=None):
    if note:
        fig.text(0.01, -0.02, note, fontsize=8, color=MUTED, ha="left", va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _grid_ax(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _plan_rgb(plan, water):
    """[H, W] zoning ids -> RGB image; water blue, unassigned light."""
    cols = np.array([matplotlib.colors.to_rgb(c) for c in ZONE_COLORS + [WATER, OPEN]])
    idx = np.where(water, 5, np.where((plan >= 0) & (plan <= 4), plan, 6))
    return cols[idx]


def _centres(idx, w):
    r, c = np.divmod(np.asarray(idx), w)
    return c, r


# ---------------------------------------------------------------------------------------------
def map_input(ch, coarse, path, name):
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw=dict(wspace=0.08))
    cmap = ListedColormap([APP_COLORS[c] for c in CHANNELS])
    ax[0].imshow(ch, cmap=cmap, vmin=0, vmax=len(CHANNELS) - 1, interpolation="nearest")
    ax[0].set_title(f"Imported app grid ({ch.shape[0]} × {ch.shape[1]})")
    present = [c for i, c in enumerate(CHANNELS) if (ch == i).any()]
    ax[0].legend(handles=[Patch(color=APP_COLORS[c], label=c.title()) for c in present],
                 loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=8)

    H, W = coarse["land_use"].shape
    lu = coarse["land_use"].copy()
    img = _plan_rgb(np.where(lu >= 0, lu, -1), coarse["water"])
    img[coarse["outside"]] = matplotlib.colors.to_rgb(OUTSIDE)
    ax[1].imshow(img, interpolation="nearest")
    ax[1].set_title(f"Agent grid {H} × {W}: existing land use")
    shown = [(z, c) for i, (z, c) in enumerate(zip(ZONES, ZONE_COLORS)) if (lu == i).any()]
    ax[1].legend(handles=[Patch(color=c, label=z) for z, c in shown]
                 + [Patch(color=WATER, label="Water"), Patch(color=OUTSIDE, label="Outside"),
                    Patch(color=OPEN, label="Open")],
                 loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=8)

    ax[2].imshow(coarse["fractions"][..., STREET], cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    e = coarse["edge_index"]
    e = e[:, e[0] < e[1]]
    x0, y0 = _centres(e[0], W)
    x1, y1 = _centres(e[1], W)
    ax[2].plot(np.vstack([x0, x1]), np.vstack([y0, y1]), color=MLP, lw=1.6, solid_capstyle="round")
    ax[2].set_title(f"Street share + street graph ({int(coarse['street'].sum())} cells, {e.shape[1]} links)")
    ax[2].legend(handles=[Line2D([], [], color=MLP, lw=2, label="Street link"),
                          Patch(color="#444444", label="Darker = more street")],
                 loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8)
    for a in ax:
        _grid_ax(a)
    fig.suptitle(f"Stage 1 — {name}", x=0.01, ha="left", fontweight="bold", color=INK)
    _save(fig, path)


def zoning_plans(city, plans, path):
    order = [("rule", "Rule-based"), ("anneal+greedy", "Simulated annealing"),
             ("mlp", "PPO MLP"), ("gnn", "PPO GNN")]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.6), gridspec_kw=dict(wspace=0.06))
    for a, (key, label) in zip(ax, order):
        p = plans[key]
        a.imshow(_plan_rgb(p["plan"], city.water), interpolation="nearest")
        seed = f", seed {p['seed']}" if key in ("mlp", "gnn") else ""
        a.set_title(f"{label}{seed}\nzoning return {p['zoning']:.2f}")
        _grid_ax(a)
    fig.legend(handles=[Patch(color=c, label=z) for z, c in zip(ZONES, ZONE_COLORS)]
               + [Patch(color=WATER, label="Water / outside")],
               loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Stage 3 — zoning plans (PPO: best seed)", x=0.01, ha="left", fontweight="bold", color=INK)
    _save(fig, path)


def _route_share_on_streets(paths, built, edge_index):
    """% of built route links that are links of the imported street graph."""
    links = [(a, b) for r in np.flatnonzero(built) for a, b in zip(paths[r], paths[r][1:])]
    if not links:
        return None
    graph = set(map(tuple, edge_index.T.tolist()))
    return 100.0 * np.mean([(int(a), int(b)) in graph for a, b in links])


def transit_routes(city, coarse, plans, best_arch, path):
    W = city.water.shape[1]
    panels = [("anneal+greedy", "Annealing plan + greedy routes"),
              (best_arch, f"PPO {best_arch.upper()} plan + PPO routes")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw=dict(wspace=0.12))
    for a, (key, label) in zip(ax, panels):
        p = plans[key]
        a.imshow(_plan_rgb(p["plan"], city.water), alpha=0.35, interpolation="nearest")
        st = np.argwhere(coarse["street"])
        a.scatter(st[:, 1], st[:, 0], s=6, color="#6b6b6b", alpha=0.5, lw=0)
        for r, route in enumerate(p["paths"]):
            x, y = _centres(route, W)
            if p["built"][r]:
                a.plot(x, y, color=MLP, lw=3.2, solid_capstyle="round", zorder=3)
                a.scatter([x[0], x[-1]], [y[0], y[-1]], s=46, color=MLP, edgecolor="white", lw=1.5, zorder=4)
            else:
                a.plot(x, y, color=REF, lw=1.0, ls=(0, (3, 2)), alpha=0.7, zorder=2)
        share = _route_share_on_streets(p["paths"], p["built"], coarse["edge_index"])
        share_txt = "no routes built" if share is None else f"{share:.0f}% of route links on imported streets"
        a.set_title(f"{label}\n{int(p['built'].sum())}/{len(p['paths'])} routes built · "
                    f"transit return {p['transit']:.4f}\n{share_txt}")
        _grid_ax(a)
    fig.legend(handles=[Line2D([], [], color=MLP, lw=3, label="Built route"),
                        Line2D([], [], color=REF, lw=1, ls=(0, (3, 2)), label="Candidate, not built"),
                        Line2D([], [], marker="o", ls="", color="#6b6b6b", label="Street cell")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    mode = "routes follow imported streets" if city.on_streets else "routes on the full grid (street network too small)"
    fig.suptitle(f"Stage 3 — transit routes ({mode})", x=0.01, ha="left", fontweight="bold", color=INK)
    _save(fig, path)


def _hbar(ax, labels, means, sds, colors, fmt):
    y = np.arange(len(labels))
    ax.barh(y, means, xerr=sds, color=colors, height=0.62, error_kw=dict(ecolor=MUTED, lw=1, capsize=3))
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    span = max(abs(m) + (s or 0) for m, s in zip(means, sds)) or 1
    for yi, m, s in zip(y, means, sds):
        off = (s or 0) + 0.02 * span
        ax.text(m + off if m >= 0 else m - off, yi, fmt.format(m), va="center",
                ha="left" if m >= 0 else "right", fontsize=9, color=INK)
    lo = min(0, min(m - (s or 0) for m, s in zip(means, sds)))
    hi = max(0, max(m + (s or 0) for m, s in zip(means, sds)))
    pad = 0.18 * (hi - lo or 1)
    ax.set_xlim(lo - (pad if lo < 0 else 0), hi + pad)


def _stats(rows, stage, policy):
    v = [r["reward"] for r in rows if r["stage"] == stage and r["policy"] == policy]
    return np.mean(v), np.std(v), len(v)


def stage3_results(rows, optimum, path, seeds, epochs):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(wspace=0.62))
    spec = [("zoning", ["anneal", "mlp", "gnn", "rule", "random"], "{:.2f}"),
            ("transit", ["optimum", "mlp", "gnn", "greedy", "shortest", "random"], "{:.4f}")]
    for a, (stage, order, fmt) in zip(ax, spec):
        labels, means, sds, cols = [], [], [], []
        for p in order:
            name, col = POLICY_STYLE[p]
            if p == "optimum":
                m, s, n = optimum, 0.0, 1
            else:
                m, s, n = _stats(rows, stage, p)
            labels.append(f"{name} (n={n})" if p != "optimum" else f"{name} (all subsets)")
            means.append(m); sds.append(s); cols.append(col)
        _hbar(a, labels, means, sds, cols, fmt)
        a.set_title(f"{stage.title()} — episode return")
        a.set_xlabel("Return (mean ± SD over seeds)")
    _save(fig, path, note=f"Synthetic proxy rewards on this map · PPO: {seeds} seed(s) × {epochs} updates · "
                          f"baselines: 5 seeds · bars = mean, whiskers = SD")


def training_curves(curves3, curves4, rows3, scores4, path):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), gridspec_kw=dict(hspace=0.45, wspace=0.25))
    ref = {"zoning": ("anneal", "Annealing mean"), "transit": ("greedy", "Greedy mean"),
           "pricing": ("Grid search", "Grid search mean"), "maintenance": ("Worst first", "Worst-first mean")}
    for a, stage in zip(ax.ravel(), ["zoning", "transit", "pricing", "maintenance"]):
        cs = curves3 if stage in ("zoning", "transit") else curves4
        rows = rows3 if stage in ("zoning", "transit") else scores4
        archs = ["mlp", "gnn"] if stage in ("zoning", "transit") else ["ppo"]
        for arch in archs:
            col = GNN if arch == "gnn" else MLP
            by_seed = defaultdict(list)
            for c in cs:
                if c["stage"] == stage and c["policy"] == arch:
                    by_seed[c["seed"]].append((c["steps"], c["reward"]))
            for pts in by_seed.values():
                x, y = zip(*sorted(pts))
                a.plot(x, y, color=col, lw=1, alpha=0.35)
            if by_seed:
                n = min(len(p) for p in by_seed.values())
                xs = [x for x, _ in sorted(next(iter(by_seed.values())))[:n]]
                ys = np.mean([[y for _, y in sorted(p)[:n]] for p in by_seed.values()], axis=0)
                a.plot(xs, ys, color=col, lw=2.2, label=f"{'PPO ' + arch.upper() if arch != 'ppo' else 'PPO'} "
                                                         f"(mean of {len(by_seed)} seed{'s' if len(by_seed) > 1 else ''})")
        for pol, label, style in [(ref[stage][0], ref[stage][1], "--"), ("random", "Random mean", ":"),
                                  ("Random", "Random mean", ":")]:
            v = [r["reward"] for r in rows if r["stage"] == stage and r["policy"] == pol]
            if v:
                a.axhline(np.mean(v), color=REF if style == "--" else MUTED, ls=style, lw=1.2, label=label)
        lo, hi = a.get_ylim()
        mid, need = (lo + hi) / 2, 0.02 * max(abs((lo + hi) / 2), 1e-9)
        if hi - lo < need:  # all values nearly equal: do not magnify noise
            a.set_ylim(mid - need, mid + need)
            a.text(0.02, 0.04, "All policies within ±1% — differences are negligible",
                   transform=a.transAxes, fontsize=8, color=MUTED)
        a.set_title(stage.title())
        a.set_xlabel("Training steps")
        a.set_ylabel("Evaluation return")
        a.grid(color=GRID, lw=0.8)
        a.legend(fontsize=8, loc="best")
    _save(fig, path, note="Thin lines = individual seeds · thick = mean · dashed = strongest baseline · "
                          "dotted = random policy")


def stage4_results(scores, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(wspace=0.4))
    for a, stage in zip(ax, ["pricing", "maintenance"]):
        names = list(dict.fromkeys(r["policy"] for r in scores if r["stage"] == stage))
        names = ["PPO"] + [n for n in names if n != "PPO"]
        stats = [_stats(scores, stage, n) for n in names]
        _hbar(a, [f"{n} (n={s[2]})" for n, s in zip(names, stats)], [s[0] for s in stats],
              [s[1] for s in stats], [MLP if n == "PPO" else BASE for n in names], "{:.3f}")
        sub = ""
        if stage == "pricing":
            ppo = [r for r in scores if r["stage"] == "pricing" and r["policy"] == "PPO"]
            fares = sorted({(r["fare"], r["congestion_charge"]) for r in ppo})
            sub = "PPO final (fare, congestion charge): " + ", ".join(f"({f:g}, {c:g})" for f, c in fares)
        means = [s[0] for s in stats]
        if max(means) - min(means) < 0.005 * max(abs(m) for m in means):
            sub = f"All policies within {max(means) - min(means):.4f}: this task barely changes the outcome"
        a.set_title(f"{stage.title()} — episode return" + (f"\n{sub}" if sub else ""))
        a.set_xlabel("Return (mean ± SD)")
    _save(fig, path, note="Stage 4 runs on the stand-in simulator, starting from this map's best PPO handoff city")


def equity(rows, districts, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(wspace=0.55))
    keys = list(dict.fromkeys((r["stage"], r["policy"]) for r in rows))
    labels = [f"{'Price' if s == 'pricing' else 'Maint'}: {p}" for s, p in keys]
    cols = [MLP if p == "PPO" else BASE for _, p in keys]
    for a, metric, title in [(ax[0], "gini", "Accessibility Gini (lower = fairer)"),
                             (ax[1], "burden_gap", "Burden gap between districts (lower = fairer)")]:
        st = [[r[metric] for r in rows if (r["stage"], r["policy"]) == k] for k in keys]
        _hbar(a, labels, [np.mean(v) for v in st], [np.std(v) for v in st], cols, "{:.3f}")
        a.set_title(title)
    sub = [d for d in districts if d["stage"] == "pricing" and d["policy"] == "PPO"]
    names = list(dict.fromkeys(d["district"] for d in sub))
    vals = [[d["accessibility"] for d in sub if d["district"] == n] for n in names]
    y = np.arange(len(names))
    ax[2].barh(y, [np.mean(v) for v in vals], xerr=[np.std(v) for v in vals], color=MLP, height=0.62,
               error_kw=dict(ecolor=MUTED, lw=1, capsize=3))
    ax[2].set_yticks(y, names)
    ax[2].invert_yaxis()
    ax[2].grid(axis="x", color=GRID, lw=0.8)
    ax[2].set_axisbelow(True)
    for yi, v in zip(y, vals):
        ax[2].text(np.mean(v), yi, f" {np.mean(v):.2f}", va="center", fontsize=9, color=INK)
    ax[2].set_title("Hansen accessibility by district\n(PPO pricing, population-weighted)")
    _save(fig, path, note="Districts are the four grid quadrants (NW, NE, SW, SE) used by experiments/equity.py")


def zoning_full(ch, zones, plans, path, plan_shape):
    """Zoning painted onto the imported app grid (same size as the import)."""
    order = [("anneal+greedy", "Simulated annealing"), ("mlp", "PPO MLP"), ("gnn", "PPO GNN")]
    app = np.array([matplotlib.colors.to_rgb(APP_COLORS[c]) for c in CHANNELS])
    zcol = np.array([matplotlib.colors.to_rgb(c) for c in ZONE_COLORS])
    h, w = ch.shape
    fig, ax = plt.subplots(1, 4, figsize=(18, 18 * h / w / 4 + 1.9), gridspec_kw=dict(wspace=0.05))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.78, bottom=0.14)
    ax[0].imshow(app[ch], interpolation="nearest")
    ax[0].set_title(f"Imported map ({h} × {w})")
    _grid_ax(ax[0])
    for a, (key, label) in zip(ax[1:], order):
        z = zones[key]
        rgb = np.where((z >= 0)[..., None], zcol[np.clip(z, 0, 4)], app[ch])
        a.imshow(rgb, interpolation="nearest")
        seed = f", seed {plans[key]['seed']}" if key in ("mlp", "gnn") else ""
        a.set_title(f"{label}{seed}\n{h} × {w}, zoning return {plans[key]['zoning']:.2f}")
        _grid_ax(a)
    fig.legend(handles=[Patch(color=c, label=z) for z, c in zip(ZONES, ZONE_COLORS)]
               + [Patch(color=APP_COLORS[k], label=k.capitalize()) for k in ("street", "water", "outside")],
               loc="lower center", ncol=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Zoning at the imported map's size", x=0.01, ha="left", fontweight="bold", color=INK)
    H, W = plan_shape
    _save(fig, path, f"Agents plan on a {H} × {W} grid with the map's aspect ratio (blocks of about "
                     f"{h / H:.1f} × {w / W:.1f} app cells); each app cell takes its block's zone. "
                     "Streets, water and out-of-bound cells keep their imported label.")
