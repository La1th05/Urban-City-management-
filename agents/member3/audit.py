"""Check a saved comparison without fitting a model or opening PPO checkpoints."""

import argparse
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean, pstdev

from PIL import Image

SOURCES = ("none", "real", "random", "handcrafted")
STAGES = ("zoning", "transit")
MODELS = ("mlp", "gnn")
SEEDS = ("0", "1", "2")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def indexed(path, fields, expected):
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in fields)
            require(key not in table, f"Duplicate row {key} in {path.name}")
            table[key] = row
    require(set(table) == set(expected), f"Unexpected or missing keys in {path.name}")
    return table


def close(a, b, label):
    x, y = float(a), float(b)
    require(
        math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, abs_tol=1e-8, rel_tol=1e-7),
        f"{label} mismatch ({x}, {y})",
    )


def check_exports(data, manifest):
    from .city import City, Config

    require(
        manifest["training_seeds"] == [0, 1, 2]
        and manifest["city_seed"] == 0
        and manifest["encoder_seed"] == 0
        and manifest["updates"] == 8,
        "Unexpected run settings",
    )
    hashes = set()
    for src in SOURCES:
        city = City(Config(embedding_source=src, data_dir=str(data)))
        if src == "none":
            require(not city.emb.any(), "The infrastructure control must have zero embeddings")
            continue
        sha = hashlib.sha256(city.emb.tobytes()).hexdigest()
        require(sha == manifest["features"][src], f"Incorrect feature file for {src}")
        require(sha not in hashes and city.emb.std() > 1e-8, f"Repeated or empty export for {src}")
        hashes.add(sha)


def check_stage_rows(folder, pairs):
    from agents.stage34_sim import Stage34Config

    cfg = Stage34Config()
    checks = indexed(
        folder / "stage_checks.csv", ("input", "model", "seed"), product(SOURCES, MODELS, SEEDS)
    )
    for (src, arch, seed), row in checks.items():
        key = (src, arch, seed)
        require(
            0 < int(row["pricing_steps"]) <= cfg.pricing_steps
            and 0 < int(row["maintenance_steps"]) <= cfg.maintenance_steps,
            f"Invalid steps {key}",
        )
        amount = float(row["remaining_budget"])
        require(math.isfinite(amount) and amount >= -1e-7, f"Invalid balance {key}")
        require(row["mode"] == "synthetic interface check", f"Unexpected evaluation mode {key}")
    for src in SOURCES:
        seq = indexed(folder / f"{src}_integrated.csv", ("policy", "seed"), product(MODELS, SEEDS))
        for (arch, seed), row in seq.items():
            close(row["zoning"], pairs[src, "zoning", arch, seed]["reward"], "Replayed zoning return")
            require(
                math.isfinite(float(row["transit_after_zoning"]))
                and 0 <= float(row["budget"]) <= 1
                and 0 <= int(row["routes"]) <= 8,
                "Invalid transit output",
            )


def audit(folder, data):
    manifest = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    check_exports(data, manifest)
    dims = ("input", "stage", "model")
    comparison = indexed(folder / "comparison.csv", dims, product(SOURCES, STAGES, MODELS))
    pairs = indexed(folder / "paired.csv", (*dims, "seed"), product(SOURCES, STAGES, MODELS, SEEDS))
    random = {}
    wins = 0
    for (src, stage, arch), row in comparison.items():
        expected = "synthetic" if src == "none" else "composed"
        require(
            row["n"] == "3"
            and row["data_label"] == expected
            and row["reward_source"] == "synthetic simulator"
            and row["city_seed"] == "0",
            "Wrong run label",
        )
        samples, count = [], 0
        for seed in SEEDS:
            pair = pairs[src, stage, arch, seed]
            score, base = float(pair["reward"]), float(pair["paired_random"])
            close(pair["delta"], score - base, "Pair difference")
            close(base, random.setdefault((stage, seed), base), "Paired random return")
            samples.append(score)
            count += int(score > base)
        close(row["mean"], mean(samples), "Mean")
        close(row["std"], pstdev(samples), "Population standard deviation")
        require(int(row["wins_vs_random"]) == count, "Incorrect win count")
        wins += count
    for src in SOURCES:
        methods = {"zoning": ("random", "rule", "anneal"), "transit": ("random", "greedy", "shortest")}
        keys = [(s, m) for s in STAGES for m in (*MODELS, *methods[s])]
        table = indexed(folder / f"{src}_summary.csv", ("stage", "policy"), keys)
        for (stage, name), row in table.items():
            if name in MODELS:
                for col in ("mean", "std", "n"):
                    close(row[col], comparison[src, stage, name][col], f"{src} {col}")
            else:
                require(
                    row["n"] == "5"
                    and math.isfinite(float(row["mean"]))
                    and math.isfinite(float(row["std"]))
                    and float(row["std"]) >= 0,
                    "Invalid baseline",
                )
    check_stage_rows(folder, pairs)
    for name in ["comparison.png"] + [s + "_curves.png" for s in SOURCES]:
        with Image.open(folder / name) as image:
            image.verify()
    print(f"PASS: 3 image inputs, 16 groups, 48 paired scores, {wins}/48 wins, 24 handoffs, 5 figures")
    return wins


def replay(runs):
    from .check_stage_handoff import (
        MaintenanceEnv,
        PricingEnv,
        Stage34Config,
        episode,
        load_state,
    )

    for src, arch, seed in product(SOURCES, MODELS, range(3)):
        state = load_state(runs / src / f"handoff_{arch}_{seed}.npz")
        cfg = Stage34Config(max_edges=state.edge_index.shape[1])
        p, _ = episode(
            PricingEnv(initial_state=state, config=cfg), state, seed, cfg.pricing_steps, True
        )
        m, _ = episode(
            MaintenanceEnv(initial_state=p, config=cfg), p, seed, cfg.maintenance_steps, False
        )
        require(m.budget <= p.budget + 1e-6, "Maintenance exceeded the available budget")
    print("PASS: replayed 24 handoffs with fixed pricing and maintenance decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--replay", type=Path, help="Optional runs directory containing all 24 NPZ files"
    )
    args = parser.parse_args()
    audit(args.report, args.data_dir)
    if args.replay:
        replay(args.replay)
