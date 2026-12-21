"""Generate a full set of plots for one imported map.

    python -m map_report --grid map_grid.json            # full run (3 seeds, 8 PPO updates)
    python -m map_report --grid map_grid.json --quick    # 1 seed, 3 updates: a fast preview

Each distinct map gets its own folder, outputs/maps/<file-name>-<content-hash>/, so a new map
never overwrites an earlier one and re-running the same map resumes its saved checkpoints.

Lines that start with "PROGRESS <percent> <text>" are read by the GUI dialog (map_report.gui).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import math
import os
import re
import time
import traceback
from pathlib import Path

import numpy as np

from encoders.map_adapter import PLAN_TO_APP_LABEL, adapt, load_input, paint_plan, plan_grid

STAGE34_SEEDS = (0, 1, 2, 3, 4)


@contextlib.contextmanager
def grid_size(H: int, W: int):
    """Run a block with common.get_settings() reporting H x W (pydantic-settings lets environment
    variables override .env). Every member's code then sizes its grids to this map's planning
    grid; outside the block, .env applies again (the synthetic city stays 20 x 20)."""
    old = {k: os.environ.get(k) for k in ("H", "W")}
    os.environ["H"], os.environ["W"] = str(H), str(W)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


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


def city_fingerprint(city) -> str:
    """Hash of what training sees (grid, demand, road links, candidate routes).

    Checkpoints are stored under it, so a change to the importer, adapter or City code
    retrains instead of silently resuming policies trained on the old city."""
    from agents.member3.envs import TransitEnv

    env = TransitEnv(city)
    h = hashlib.sha256()
    for a in (city.nodes, env.state.edge_index, env.state.edge_time_min, env.state.demand):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr([list(map(int, p)) for p in env.paths]).encode())
    return h.hexdigest()[:10]


def evaluate_city(city, runs: Path, seeds: int, epochs: int, stage4_updates: int, pct=(6, 95)) -> dict:
    """Stage 3 baselines + PPO, zoning -> transit handoffs, and Stage 4 on the best PPO handoff.

    Used for the imported map and, unchanged, for the synthetic reference city."""
    import torch

    from agents.member3.envs import TransitEnv, ZoningEnv
    from agents.member3.learn import play, train

    from . import stage4

    torch.set_num_threads(1)
    lo, hi = pct
    at = lambda f: lo + (hi - lo) * f  # noqa: E731
    runs.mkdir(parents=True, exist_ok=True)
    ckpt = runs / f"ckpt-{city_fingerprint(city)}"
    ckpt.mkdir(exist_ok=True)

    log(at(0.0), "Baselines: random, rule, annealing, greedy, shortest-path")
    rows = []
    for stage, env_cls, policies in (("zoning", ZoningEnv, ["random", "rule", "anneal"]),
                                     ("transit", TransitEnv, ["random", "greedy", "shortest"])):
        env = env_cls(city)
        for p in policies:
            for sd in range(5):
                rows.append(dict(stage=stage, policy=p, seed=sd, reward=float(play(env, p, sd))))
    opt, opt_routes = transit_optimum(city)

    models, curves = {}, []
    jobs = [(st, a, sd) for st in ("zoning", "transit") for a in ("mlp", "gnn") for sd in range(seeds)]
    for i, (stage, arch, sd) in enumerate(jobs):
        log(at(0.05 + 0.6 * i / len(jobs)), f"Training {stage} {arch.upper()} seed {sd} ({i + 1}/{len(jobs)})")
        model, history = train(city, stage, arch, sd, epochs, ckpt)
        history = history[:epochs]
        models[stage, arch, sd] = model
        rows.append(dict(stage=stage, policy=arch, seed=sd, reward=float(history[-1]["reward"])))
        curves += [dict(stage=stage, policy=arch, seed=sd, steps=h["steps"], reward=h["reward"]) for h in history]

    log(at(0.68), "Running zoning -> transit on each trained policy")
    integrated, plans = [], {}
    for arch in ("mlp", "gnn"):
        for sd in range(seeds):
            r = run_plan(city, models["zoning", arch, sd], models["transit", arch, sd], arch, sd)
            np.savez_compressed(runs / f"handoff_{arch}_{sd}.npz", **vars(r["handoff"]))
            integrated.append(dict(policy=arch, seed=sd, zoning=r["zoning"], transit_after_zoning=r["transit"],
                                   routes=int(r["built"].sum()), budget_left=float(r["handoff"].budget)))
            if arch not in plans or r["zoning"] > plans[arch]["zoning"]:
                plans[arch] = dict(r, seed=sd)
    plans["anneal+greedy"] = dict(run_plan(city, "anneal", "greedy", "mlp", 0), seed=0)
    plans["rule"] = dict(run_plan(city, "rule", "greedy", "mlp", 0), seed=0)
    best_arch = max(("mlp", "gnn"), key=lambda a: plans[a]["zoning"] + plans[a]["transit"])

    log(at(0.75), f"Stage 4: pricing and maintenance on the PPO {best_arch.upper()} city")
    st4 = stage4.run(plans[best_arch]["handoff"].stage34(), seeds=seeds, updates=stage4_updates,
                     progress=lambda f, t: log(at(0.75 + 0.25 * f), t))
    return dict(rows=rows, curves=curves, opt=opt, opt_routes=opt_routes, integrated=integrated,
                plans=plans, best_arch=best_arch, st4=st4)


def synthetic_reference(out_root: Path, seeds: int, epochs: int, stage4_updates: int, k: int,
                        budget: float) -> dict:
    """The deck's baseline city (city seed 0, no image features), same settings; computed once, cached."""
    from agents.member3.city import City, Config

    city = City(Config(city_seed=0, k=k, budget=budget))
    folder = (Path(out_root) / "_synthetic_city0" /
              f"s{seeds}_e{epochs}_u{stage4_updates}_k{k}_b{budget:g}_{city_fingerprint(city)}")
    cache = folder / "results.json"
    if cache.exists():
        log(96, f"Synthetic reference city: cached ({folder.name})")
        return json.loads(cache.read_text())
    res = evaluate_city(city, folder / "runs", seeds, epochs, stage4_updates, pct=(70, 96))
    data = dict(rows=res["rows"], opt=res["opt"], stage4=res["st4"]["scores"],
                facts=dict(name="Synthetic city (seed 0)", buildable_cells=int(len(city.ids)),
                           street_links=None, routes_on="land grid"))
    cache.write_text(json.dumps(data))
    return data


def generate(grid: Path, out_root: Path, seeds: int = 3, epochs: int = 8, k: int = 8,
             budget: float = 1.0, stage4_updates: int = 20, fine_cell_m: float = 0.0,
             compare: bool = True, plan_cells: int = 400) -> Path:
    from . import compare as cmp
    from . import plots

    t0 = time.time()
    grid = Path(grid)
    log(2, f"Reading {grid.name}")
    ch, mpp = load_input(str(grid))
    fine_m = fine_cell_m or mpp
    if not fine_m:
        raise ValueError("Metres per app cell unknown: export the grid from the app or pass --fine-cell-m.")
    h, w = ch.shape
    H, W = plan_grid(h, w, plan_cells)  # the map's own shape, not .env's 20 x 20
    out = Path(out_root) / f"{map_name(grid)}_plan{H}x{W}"
    figs = out / "plots"
    runs = out / "runs"
    for d in (out, figs, runs):
        d.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    cells = json.loads(grid.read_text(encoding="utf-8"))
    cells = cells["cells"] if isinstance(cells, dict) else cells
    (out / "map_grid.json").write_text(json.dumps({"meters_per_cell": fine_m, "cells": cells}))

    with grid_size(H, W):
        # ---- Stage 1: app grid -> planning grid with the map's aspect ratio -------------------
        log(3, f"App grid {h} x {w} -> planning grid {H} x {W} (blocks of about {h / H:.1f} x {w / W:.1f} app cells)")
        coarse = adapt(ch, float(fine_m), H, W)
        npz = out / "map_city.npz"
        np.savez(npz, **coarse)
        n_street, n_links = int(coarse["street"].sum()), int(coarse["edge_index"].shape[1] // 2)
        if n_links < H:
            warnings.append(f"Street network looks too small: {n_street} street cells, {n_links} links.")
        plots.map_input(ch, coarse, figs / "01_map_input.png", grid.name)

        city = build_city(npz, k, budget, warnings)

        # ---- Stages 3-4 on this map -------------------------------------------------------
        res = evaluate_city(city, runs, seeds, epochs, stage4_updates, pct=(6, 70 if compare else 95))
        rows, curves, opt, plans, best_arch, st4 = (res[x] for x in ("rows", "curves", "opt", "plans", "best_arch", "st4"))
        write_csv(out / "stage3_scores.csv", rows)
        write_csv(out / "stage3_curves.csv", curves)
        write_csv(out / "integrated.csv", res["integrated"])
        for st in ("pricing", "maintenance"):
            m = [mean_sd(st4["scores"], stage=st, policy=p)[0] for p in {r["policy"] for r in st4["scores"] if r["stage"] == st}]
            if max(m) - min(m) < 0.005 * max(abs(x) for x in m):
                warnings.append(f"Stage 4 {st}: all policies score within {max(m) - min(m):.4f}, "
                                "so this task barely changes the outcome on this city.")
        write_csv(out / "stage4_scores.csv", st4["scores"])
        write_csv(out / "stage4_curves.csv", st4["curves"])
        write_csv(out / "equity.csv", st4["equity"])

        plots.zoning_plans(city, plans, figs / "02_zoning_plans.png")
        plots.transit_routes(city, coarse, plans, best_arch, figs / "03_transit_routes.png")
        plots.stage3_results(rows, opt, figs / "04_results_zoning_transit.png", seeds, epochs)
        plots.training_curves(curves, st4["curves"], rows, st4["scores"], figs / "05_training_curves.png")
        plots.stage4_results(st4["scores"], figs / "06_pricing_maintenance.png")
        plots.equity(st4["equity"], st4["districts"], figs / "07_equity.png")

        # ---- Zoning at the imported map's own size ---------------------------------------
        blocked = coarse["water"] | coarse["outside"]
        full = {}
        for key in ("rule", "anneal+greedy", "mlp", "gnn"):
            zone = paint_plan(ch, plans[key]["plan"], blocked)
            full[key] = zone
            painted = [[PLAN_TO_APP_LABEL[z] if z >= 0 else cells[r][c] for c, z in enumerate(row)]
                       for r, row in enumerate(zone.tolist())]
            name = key.replace("+", "_")
            (out / f"zoning_full_{name}.json").write_text(
                json.dumps({"meters_per_cell": fine_m, "cells": painted}))
        plots.zoning_full(ch, full, plans, figs / "09_zoning_full_size.png", (H, W))

    # ---- Comparison with the synthetic baseline city ------------------------------------
    vs = None
    if compare:
        syn = synthetic_reference(out_root, seeds, epochs, stage4_updates, city.cfg.k, budget)
        mine = dict(rows=rows, opt=opt, stage4=st4["scores"],
                    facts=dict(name="This map", buildable_cells=int(len(city.ids)), street_links=n_links,
                               routes_on="imported streets" if city.on_streets else "land grid (fallback)"))
        table = cmp.compare(mine, syn)
        write_csv(out / "comparison.csv", table)
        cmp.plot(table, mine["facts"], syn["facts"], figs / "08_map_vs_synthetic.png", seeds, epochs)
        vs = {f"{r['stage']}/{r['policy']}": {k2: (None if math.isnan(r[k2]) else round(r[k2], 4))
                                               for k2 in ("map_pct", "synthetic_pct", "map_raw", "synthetic_raw")}
              for r in table}

    # ---- Summary ------------------------------------------------------------------------
    summary = dict(
        map=grid.name, folder=out.name, seconds=round(time.time() - t0, 1),
        settings=dict(app_grid=[h, w], plan_grid=[H, W], plan_cells=plan_cells, seeds=seeds, ppo_updates=epochs, k=city.cfg.k, budget=budget,
                      stage4_updates=stage4_updates, fine_cell_m=float(fine_m),
                      coarse_cell_m=float(coarse["cell_m"])),
        map_stats=dict(street_cells=n_street, street_links=n_links,
                       transit_on_streets=bool(city.on_streets), buildable_cells=int(len(city.ids)),
                       water_cells=int(coarse["water"].sum()), outside_cells=int(coarse["outside"].sum())),
        stage3={f"{st}/{p}": dict(zip(("mean", "sd", "n"), mean_sd(rows, stage=st, policy=p)))
                for st, p in sorted({(r["stage"], r["policy"]) for r in rows})},
        transit_optimum=dict(reward=opt, routes=res["opt_routes"]),
        stage4_city=f"PPO {best_arch.upper()} seed {plans[best_arch]['seed']}",
        vs_synthetic_pct_of_reference=vs,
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
    ap.add_argument("--no-compare", action="store_true", help="skip the synthetic-city comparison")
    ap.add_argument("--plan-cells", type=int, default=400,
                    help="planning-grid size (cells, about); the grid keeps the map's aspect ratio")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.epochs, a.stage4_updates = 1, 3, 8
    if not 16 <= a.plan_cells <= 2500:
        ap.error("--plan-cells must be between 16 and 2500")
    if min(a.seeds, a.epochs, a.stage4_updates, a.k) < 1:
        ap.error("seeds, epochs, stage4-updates and k must be positive")
    try:
        out = generate(a.grid, a.out, a.seeds, a.epochs, a.k, a.budget, a.stage4_updates, a.fine_cell_m,
                       compare=not a.no_compare, plan_cells=a.plan_cells)
    except Exception as exc:  # the GUI shows this line
        traceback.print_exc()
        print(f"ERROR {exc}", flush=True)
        raise SystemExit(1)
    print(f"OUTPUT {out}", flush=True)


if __name__ == "__main__":
    main()
