"""Run the project exporter and paired, frozen-input experiments on the composed city."""

import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from encoders.mae import Encoder

from common import get_settings
from encoders.city_tiles import make_land_use_map

from .encoder_report import LABELS, report
from .eurosat_rgb import MD5, URL, cache

FILES = {
    "real": "embeddings_city0.npy",
    "random": "embeddings_random_s0_city0.npy",
    "handcrafted": "embeddings_handcrafted_city0.npy",
}
TAGS = {"real": "ssl", "random": "random", "handcrafted": "handcrafted"}


def validate_checkpoint(cfg):
    ck = torch.load("encoder.pt", map_location="cpu", weights_only=True)
    params = ck["config"]
    if (params["img_size"], params["in_ch"], params["dim"]) != (cfg.T, cfg.C, cfg.D):
        raise ValueError("Checkpoint size, channels or width do not match settings.")
    if ck["norm"]["source"] != "eurosat":
        raise ValueError("Checkpoint provenance is not EuroSAT.")
    for k in ("mean", "std"):
        a = np.asarray(ck["norm"][k])
        if a.shape != (cfg.C,) or not np.isfinite(a).all() or (k == "std" and a.min() <= 0):
            raise ValueError("Bad normalization statistics")
    enc = Encoder(**{k: params[k] for k in ("img_size", "in_ch", "patch", "dim", "heads", "depth")})
    enc.load_state_dict(ck["encoder"], strict=True)
    if not all(torch.isfinite(t).all() for t in enc.parameters()):
        raise ValueError("Non-finite checkpoint")
    print("PASS: encoder matched all parameters, width", cfg.D, "epochs recorded", params.get("epochs"))
    return dict(
        config=params,
        norm=ck["norm"],
        sha256=hashlib.sha256(Path("encoder.pt").read_bytes()).hexdigest(),
    )


def export(source, cfg):
    from .city import City, Config

    target = Path("data") / FILES[source]
    meta = Path("data/city_seed0.npz")
    stamp = Path("data") / (source + ".ok")
    if not (
        (source != "real" or Path("data/embeddings.npy").is_file())
        and stamp.exists()
        and target.exists()
        and meta.exists()
        and stamp.read_text() == hashlib.sha256(target.read_bytes()).hexdigest()
    ):
        print("Exporting", LABELS[source])
        arg = [
            sys.executable,
            "-P",
            "-m",
            "encoders.export_embeddings",
            "--ckpt",
            "encoder.pt",
            "--city",
            "composed",
            "--city-seed",
            "0",
            "--seed",
            "0",
            "--out-dir",
            "data",
            "--variant",
            TAGS[source],
        ]
        subprocess.run(arg, check=True, env=dict(os.environ, TORCH_FORCE_WEIGHTS_ONLY_LOAD="1"))
    land, water = make_land_use_map(cfg.H, cfg.W, seed=0)
    with np.load(meta, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["water"], water)
        np.testing.assert_array_equal(z["land_use"], land)
    x = np.load(target, allow_pickle=False)
    if (
        x.shape != (cfg.H, cfg.W, cfg.D)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or x.std() < 1e-8
    ):
        raise ValueError("Invalid input " + str(target))
    check = City(Config(embedding_source=source, city_seed=0, encoder_seed=0))
    np.testing.assert_array_equal(check.emb, x)
    stamp.write_text(hashlib.sha256(target.read_bytes()).hexdigest())
    print("PASS: city 0, verified map and input", target, x.shape)
    return x


def evaluate(source, stats, paired, stage_rows, issues):
    from .check_stage_handoff import (
        MaintenanceEnv,
        PricingEnv,
        Stage34Config,
        episode,
        load_state,
    )
    from .city import Config
    from .learn import run
    from .pipeline import pipeline

    base = Path("runs") / source
    print("Training", LABELS[source], "with seeds 0, 1, 2")
    run(Config(embedding_source=source, city_seed=0, encoder_seed=0), base, epochs=8, seeds=3)
    with (base / "scores.csv").open(newline="") as f:
        scores = {
            (r["stage"], r["policy"], int(r["seed"])): float(r["reward"]) for r in csv.DictReader(f)
        }
    for stage in ("zoning", "transit"):
        for policy in ("mlp", "gnn"):
            v = []
            gaps = []
            for seed in range(3):
                score = scores[stage, policy, seed]
                random = scores[stage, "random", seed]
                if not np.isfinite([score, random]).all():
                    raise ValueError("Non-finite reward")
                v.append(score)
                gaps.append(score - random)
                paired.append(
                    dict(
                        input=source,
                        stage=stage,
                        model=policy,
                        seed=seed,
                        reward=score,
                        paired_random=random,
                        delta=score - random,
                        city_seed=0,
                        data_label="synthetic" if source == "none" else "composed",
                        reward_source="synthetic simulator",
                    )
                )
            stats.append(
                dict(
                    input=source,
                    stage=stage,
                    model=policy,
                    n=3,
                    mean=float(np.mean(v)),
                    std=float(np.std(v)),
                    wins_vs_random=sum(g > 0 for g in gaps),
                    data_label="synthetic" if source == "none" else "composed",
                    reward_source="synthetic simulator",
                    city_seed=0,
                )
            )
    try:
        pipeline(base)
    except AssertionError as exc:
        # A genuine negative result must remain visible in the comparison.
        if "Below or equal to matched random" not in str(exc):
            raise
        issues.append(source + " | " + str(exc))
        print("RESULT:", issues[-1])
    except ValueError as exc:
        if "Insufficient distinct connected OD pairs" not in str(exc):
            raise
        issues.append(source + " | incomplete integration: " + str(exc))
        print(issues[-1])
        return
    for model in ("mlp", "gnn"):
        for seed in range(3):
            state = load_state(base / f"handoff_{model}_{seed}.npz")
            c = Stage34Config(max_edges=state.edge_index.shape[1])
            p, n = episode(
                PricingEnv(initial_state=state, config=c), state, seed, c.pricing_steps, True
            )
            m, k = episode(
                MaintenanceEnv(initial_state=p, config=c), p, seed, c.maintenance_steps, False
            )
            if m.budget > p.budget + 1e-6:
                raise ValueError("Maintenance unexpectedly increased the shared budget")
            stage_rows.append(
                dict(
                    input=source,
                    model=model,
                    seed=seed,
                    pricing_steps=n,
                    maintenance_steps=k,
                    remaining_budget=m.budget,
                    data_label="synthetic" if source == "none" else "composed",
                    mode="synthetic interface check",
                )
            )
    print("PASS: 6 stage handoffs for", source)


def run_study(project, rev, weights):
    cfg = get_settings()
    torch.set_num_threads(2)
    manifest = dict(
        integration=rev,
        checkpoint_commit=weights,
        city_seed=0,
        encoder_seed=0,
        training_seeds=[0, 1, 2],
        updates=8,
        archive=URL,
        archive_md5=MD5,
        torch=str(torch.__version__),
        numpy=np.__version__,
        checkpoint=validate_checkpoint(cfg),
    )
    cache(project, cfg)
    features = {s: export(s, cfg) for s in FILES}
    if any(np.allclose(features[s], features[t]) for s in FILES for t in FILES if s < t):
        raise ValueError("Two image encoders returned identical inputs.")
    manifest["features"] = {s: hashlib.sha256(x.tobytes()).hexdigest() for s, x in features.items()}
    np.testing.assert_array_equal(np.load("data/embeddings.npy", allow_pickle=False), features["real"])
    stats, paired, stage_rows, issues = [], [], [], []
    for source in ("real", "none", "random", "handcrafted"):
        evaluate(source, stats, paired, stage_rows, issues)
    folder = report(stats, paired, stage_rows, issues, manifest)
    status = "COMPLETE" if len(stage_rows) == 24 else "PARTIAL"
    print(f"{status}: {len(paired)} PPO runs;", len(stage_rows), "/ 24 downstream interface checks.")
    for issue in issues:
        print("NOTE:", issue)
    if len(stage_rows) != 24:
        raise RuntimeError(f"Incomplete handoffs. See {folder}")
    from .audit import audit

    audit(folder, Path("data"))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("Run python -m agents.member3.ablation from the repository root.")
    run_study(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
