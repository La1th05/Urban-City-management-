"""Generate a full set of plots for one imported map.

    python -m map_report --grid map_grid.json            # full run (3 seeds, 8 PPO updates)
    python -m map_report --grid map_grid.json --quick    # 1 seed, 3 updates: a fast preview

Each distinct map gets its own folder, outputs/maps/<file-name>-<content-hash>/, so a new map
never overwrites an earlier one and re-running the same map resumes its saved checkpoints.

Lines that start with "PROGRESS <percent> <text>" are read by the GUI dialog (map_report.gui).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np

from common import get_settings
from encoders.map_adapter import adapt, load_input

STAGE34_SEEDS = (0, 1, 2, 3, 4)


def log(pct: float, text: str) -> None:
    print(f"PROGRESS {int(pct)} {text}", flush=True)


def map_name(grid_path: Path) -> str:
    """<file stem>-<hash of the map content>: same map -> same folder, new map -> new folder."""
    data = json.loads(grid_path.read_text(encoding="utf-8"))
    cells = data["cells"] if isinstance(data, dict) else data
    mpp = data.get("meters_per_cell") if isinstance(data, dict) else None
    digest = hashlib.sha256(json.dumps([mpp, cells], separators=(",", ":")).encode()).hexdigest()[:10]
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", grid_path.stem).strip("_") or "map"
    return f"{stem}-{digest}"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def mean_sd(rows, **match):
    v = [r["reward"] for r in rows if all(r[k] == x for k, x in match.items())]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (float("nan"), float("nan"), 0)


def build_city(npz: Path, k: int, budget: float, warnings: list[str]):
    """City + TransitEnv need k distinct connected OD pairs; lower k on small maps and say so."""
    from agents.member3.city import City, Config
    from agents.member3.envs import TransitEnv

    for kk in range(k, 1, -1):
        city = City(Config(map_path=str(npz.resolve()), k=kk, budget=budget))
        try:
            TransitEnv(city)
        except ValueError:
            continue
        if kk < k:
            warnings.append(f"Only {kk} distinct candidate routes fit this map (asked for {k}).")
        if city.route_warning:
            warnings.append(city.route_warning)
        return city
    raise ValueError("This map has too little connected land for any transit route.")


def transit_optimum(city, plan=None):
    """Exact best transit return: try every subset of candidate routes (2^k, k <= 8)."""
    from agents.member3.envs import TransitEnv

    env = TransitEnv(city, plan)
    best, best_set = -np.inf, ()
    for size in range(env.k + 1):
        for subset in itertools.combinations(range(1, env.k + 1), size):
            env.reset(seed=0)
            total, ok = 0.0, True
            for a in subset:
                if not env.action_masks()[a]:
                    ok = False
                    break
                _, r, *_ = env.step(a)
                total += r
            if ok and total > best:
                best, best_set = total, subset
    return float(best), [a - 1 for a in best_set]


def run_plan(city, zoning_policy, transit_policy, arch, seed):
    """Zoning then transit on the resulting plan; mirrors agents.member3.pipeline."""
    from agents.member3.envs import Features, TransitEnv, ZoningEnv
    from agents.member3.learn import play

    graph = arch == "gnn"
    if isinstance(zoning_policy, str):
        z = ZoningEnv(city)
        zr = play(z, zoning_policy, seed)
        plan = z._land_use.copy()
    else:
        z = Features(ZoningEnv(city), graph)
        zr = play(z, zoning_policy, seed)
        plan = z.unwrapped._land_use.copy()
    if isinstance(transit_policy, str):
        t = TransitEnv(city, plan)
        tr = play(t, transit_policy, seed)
        te = t
    else:
        t = Features(TransitEnv(city, plan), graph)
        tr = play(t, transit_policy, seed)
        te = t.unwrapped
    return dict(
        zoning=float(zr),
        transit=float(tr),
        plan=plan,
        paths=[list(p) for p in te.paths],
        built=te.built.copy(),
        handoff=te.handoff(),
    )


def generate(grid: Path, out_root: Path, seeds: int = 3, epochs: int = 8, k: int = 8,
             budget: float = 1.0, stage4_updates: int = 20, fine_cell_m: float = 0.0) -> Path:
    import torch

    from agents.member3.envs import TransitEnv, ZoningEnv
    from agents.member3.learn import play, train

    from . import plots, stage4

    t0 = time.time()
    torch.set_num_threads(1)
    s = get_settings()
    grid = Path(grid)
    out = Path(out_root) / map_name(grid)
    figs = out / "plots"
    runs = out / "runs"
    for d in (out, figs, runs):
        d.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    # ---- Stage 1: app grid -> 20 x 20 agent grid ------------------------------------------
    log(2, f"Reading {grid.name}")
    ch, mpp = load_input(str(grid))
    fine_m = fine_cell_m or mpp
    if not fine_m:
        raise ValueError("Metres per app cell unknown: export the grid from the app or pass --fine-cell-m.")
    coarse = adapt(ch, float(fine_m), s.H, s.W)
    npz = out / "map_city.npz"
    np.savez(npz, **coarse)
    n_street, n_links = int(coarse["street"].sum()), int(coarse["edge_index"].shape[1] // 2)
    if n_links < s.H:
        warnings.append(f"Street network looks too small: {n_street} street cells, {n_links} links.")
    plots.map_input(ch, coarse, figs / "01_map_input.png", grid.name)

    city = build_city(npz, k, budget, warnings)

    # ---- Stage 3 baselines (5 seeds, as in learn.run) ------------------------------------
    log(6, "Baselines: random, rule, annealing, greedy, shortest-path")
    rows = []
    for stage, env_cls, policies in (("zoning", ZoningEnv, ["random", "rule", "anneal"]),
                                     ("transit", TransitEnv, ["random", "greedy", "shortest"])):
        env = env_cls(city)
        for p in policies:
            for sd in range(5):
                rows.append(dict(stage=stage, policy=p, seed=sd, reward=float(play(env, p, sd))))
    opt, opt_routes = transit_optimum(city)

    # ---- Stage 3 PPO (MLP + GNN), checkpointed and resumable per map ----------------------
    models, curves = {}, []
    jobs = [(st, a, sd) for st in ("zoning", "transit") for a in ("mlp", "gnn") for sd in range(seeds)]
    for i, (stage, arch, sd) in enumerate(jobs):
        log(10 + 60 * i / len(jobs), f"Training {stage} {arch.upper()} seed {sd} ({i + 1}/{len(jobs)})")
        model, history = train(city, stage, arch, sd, epochs, runs)
        history = history[:epochs]
        models[stage, arch, sd] = model
        rows.append(dict(stage=stage, policy=arch, seed=sd, reward=float(history[-1]["reward"])))
        curves += [dict(stage=stage, policy=arch, seed=sd, steps=h["steps"], reward=h["reward"]) for h in history]
    write_csv(out / "stage3_scores.csv", rows)
    write_csv(out / "stage3_curves.csv", curves)

    # ---- Integrated: zoning plan -> transit on that plan -> handoff ----------------------
    log(72, "Running zoning -> transit on each trained policy")
    integrated, plans = [], {}
    for arch in ("mlp", "gnn"):
        for sd in range(seeds):
            r = run_plan(city, models["zoning", arch, sd], models["transit", arch, sd], arch, sd)
            np.savez_compressed(runs / f"handoff_{arch}_{sd}.npz", **vars(r["handoff"]))
            integrated.append(dict(policy=arch, seed=sd, zoning=r["zoning"], transit_after_zoning=r["transit"],
                                   routes=int(r["built"].sum()), budget_left=float(r["handoff"].budget)))
            if arch not in plans or r["zoning"] > plans[arch]["zoning"]:
                plans[arch] = dict(r, seed=sd)
    ref = run_plan(city, "anneal", "greedy", "mlp", 0)
    plans["anneal+greedy"] = dict(ref, seed=0)
    plans["rule"] = dict(run_plan(city, "rule", "greedy", "mlp", 0), seed=0)
    write_csv(out / "integrated.csv", integrated)

    plots.zoning_plans(city, plans, figs / "02_zoning_plans.png")
    best_arch = max(("mlp", "gnn"), key=lambda a: plans[a]["zoning"] + plans[a]["transit"])
    plots.transit_routes(city, coarse, plans, best_arch, figs / "03_transit_routes.png")
    plots.stage3_results(rows, opt, figs / "04_results_zoning_transit.png", seeds, epochs)

    # ---- Stage 4 on the best PPO handoff -------------------------------------------------
    log(80, f"Stage 4: pricing and maintenance on the PPO {best_arch.upper()} city")
    st4 = stage4.run(plans[best_arch]["handoff"].stage34(), seeds=seeds, updates=stage4_updates,
                     progress=lambda f, t: log(80 + 15 * f, t))
    for st in ("pricing", "maintenance"):
        m = [mean_sd(st4["scores"], stage=st, policy=p)[0] for p in {r["policy"] for r in st4["scores"] if r["stage"] == st}]
        if max(m) - min(m) < 0.005 * max(abs(x) for x in m):
            warnings.append(f"Stage 4 {st}: all policies score within {max(m) - min(m):.4f}, "
                            "so this task barely changes the outcome on this city.")
    write_csv(out / "stage4_scores.csv", st4["scores"])
    write_csv(out / "stage4_curves.csv", st4["curves"])
    write_csv(out / "equity.csv", st4["equity"])
    plots.training_curves(curves, st4["curves"], rows, st4["scores"], figs / "05_training_curves.png")
    plots.stage4_results(st4["scores"], figs / "06_pricing_maintenance.png")
    plots.equity(st4["equity"], st4["districts"], figs / "07_equity.png")

    # ---- Summary ------------------------------------------------------------------------
    summary = dict(
        map=grid.name, folder=out.name, seconds=round(time.time() - t0, 1),
        settings=dict(H=s.H, W=s.W, seeds=seeds, ppo_updates=epochs, k=city.cfg.k, budget=budget,
                      stage4_updates=stage4_updates, fine_cell_m=float(fine_m),
                      coarse_cell_m=float(coarse["cell_m"])),
        map_stats=dict(street_cells=n_street, street_links=n_links,
                       transit_on_streets=bool(city.on_streets),
                       water_cells=int(coarse["water"].sum()), outside_cells=int(coarse["outside"].sum())),
        stage3={f"{st}/{p}": dict(zip(("mean", "sd", "n"), mean_sd(rows, stage=st, policy=p)))
                for st, p in sorted({(r["stage"], r["policy"]) for r in rows})},
        transit_optimum=dict(reward=opt, routes=opt_routes),
        stage4_city=f"PPO {best_arch.upper()} seed {plans[best_arch]['seed']}",
        warnings=warnings,
        note="Rewards come from the synthetic proxy simulator; imported maps carry no MAE embeddings.",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log(100, f"Done: {len(list(figs.glob('*.png')))} plots in {figs}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", type=Path, required=True, help="map_grid.json exported from the app")
    ap.add_argument("--out", type=Path, default=Path("outputs/maps"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8, help="PPO updates per Stage 3 policy")
    ap.add_argument("--stage4-updates", type=int, default=20)
    ap.add_argument("--k", type=int, default=8, help="candidate transit routes")
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--fine-cell-m", type=float, default=0.0)
    ap.add_argument("--quick", action="store_true", help="1 seed, 3 updates: fast preview")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.epochs, a.stage4_updates = 1, 3, 8
    if min(a.seeds, a.epochs, a.stage4_updates, a.k) < 1:
        ap.error("seeds, epochs, stage4-updates and k must be positive")
    try:
        out = generate(a.grid, a.out, a.seeds, a.epochs, a.k, a.budget, a.stage4_updates, a.fine_cell_m)
    except Exception as exc:  # the GUI shows this line
        traceback.print_exc()
        print(f"ERROR {exc}", flush=True)
        raise SystemExit(1)
    print(f"OUTPUT {out}", flush=True)


if __name__ == "__main__":
    main()
