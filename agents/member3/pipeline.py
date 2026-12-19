"""Apply local stage 1 and stage 2 checkpoints and export the state for stage 3."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from .checkpoints import latest_checkpoint, retry_io
from .city import City, Config
from .envs import Features, TransitEnv, ZoningEnv
from .learn import play, save


def pipeline(root):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text())
    import hashlib

    expected = cfg.pop("inputs")
    city = City(Config(**cfg))
    if (
        hashlib.sha256(city.nodes.tobytes() + city.water.tobytes()).hexdigest()
        != expected
    ):
        raise ValueError("Training data changed")
    with (root / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    scores = {
        (r["stage"], r["policy"], int(r["seed"])): float(r["reward"]) for r in rows
    }
    out = []
    for stage, arch, seed in sorted(scores):
        if arch not in ("mlp", "gnn") or stage != "zoning":
            continue

        def load(name):
            folder = root / f"{name}_{arch}_{seed}"
            checkpoint = latest_checkpoint(folder)
            if checkpoint is None:
                raise FileNotFoundError(f"No valid checkpoint in {folder}. Run learn first.")
            model = retry_io(lambda: MaskablePPO.load(checkpoint, device="cpu"))
            expected_meta = dict(cfg, stage=name, policy=arch, seed=seed)
            if any(model.run_meta.get(k) != v for k, v in expected_meta.items()):
                raise ValueError(f"Wrong training settings for {checkpoint}")
            if not np.isclose(model.history[-1]["reward"], scores[name, arch, seed]):
                raise ValueError("Incomplete score log. Run learn again before pipeline.")
            return model

        z = Features(ZoningEnv(city), arch == "gnn")
        zr = play(z, load("zoning"), seed)
        plan = z.unwrapped._land_use.copy()
        t = Features(TransitEnv(city, plan), arch == "gnn")
        tr = play(t, load("transit"), seed)
        s = t.unwrapped.handoff()
        retry_io(lambda: np.savez_compressed(root / f"handoff_{arch}_{seed}.npz", **vars(s)))
        out.append(
            dict(
                policy=arch,
                seed=seed,
                zoning=zr,
                transit_after_zoning=tr,
                budget=s.budget,
                routes=int(t.unwrapped.built.sum()),
                data_label=city.cfg.data_label,
            )
        )
    if not out:
        raise ValueError("Complete the training run first")
    save(root / "integrated.csv", out)
    print((root / "integrated.csv").read_text())
    failed = [
        (stage, p, n)
        for (stage, p, n), v in scores.items()
        if p in ("mlp", "gnn") and n < 3 and v <= scores[stage, "random", n]
    ]
    if failed:
        raise AssertionError(
            f"Below or equal to matched random on isolated tasks: {failed}"
        )
    print(
        "PASS: available paired PPO evaluations vs random (isolated tasks, seeds 0-2)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/member3"))
    pipeline(parser.parse_args().out)
