"""Run python -m agents.member3.learn from the repository root."""

import argparse
import csv
import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from .checkpoints import latest_checkpoint, retry_io, save_checkpoint
from .city import City, Config
from .envs import Features, TransitEnv, ZoningEnv


class GridSAGE(BaseFeaturesExtractor):
    """One GraphSAGE mean layer with explicit self and adjacent-node projections."""

    def __init__(self, observation_space):
        count, width = observation_space.shape
        super().__init__(observation_space, count * 24)
        self.d = (width - 5) // 2
        self.root = nn.Linear(self.d, 24)
        self.message = nn.Linear(self.d, 24, bias=False)
        self.dynamic = nn.Linear(5, 24, bias=False)

    def forward(self, x):
        a, b, f = torch.split(x, [self.d, self.d, 5], dim=-1)
        return torch.tanh(self.root(a) + self.message(b) + self.dynamic(f)).flatten(1)


def anneal(city, rng):
    plan = city.rule.copy()
    plan[city.water.ravel()] = -1
    best = plan.copy()
    gain = record = 0.0
    for t in np.geomspace(0.16, 0.001, 4000):
        i = rng.choice(city.ids)
        old, new = plan[i], rng.integers(5)
        near = plan[city.adj[i]]

        def score(a):
            return (
                city.suit[i, a]
                - 0.15 * ((a == 0) * (near == 2) + (a == 2) * (near == 0)).sum()
                + 0.06 * ((a == 0) * (near == 3) + (a == 3) * (near == 0)).sum()
            )

        delta = score(new) - score(old)
        if delta > 0 or rng.random() < np.exp(delta / t):
            plan[i] = new
            gain += delta
            if gain > record:
                best, record = plan.copy(), gain
    return best


def play(env, policy, seed):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    e = env.unwrapped
    if policy == "anneal":
        plan = anneal(e.city, rng)
    total = 0.0
    while True:
        mask = env.action_masks()
        if policy == "random":
            a = rng.choice(np.flatnonzero(mask))
        elif policy in ("rule", "anneal"):
            a = (e.city.rule if policy == "rule" else plan)[e._cursor()]
        elif policy in ("greedy", "shortest"):
            scores = e.gains[:, 1].copy()
            if policy == "shortest":
                scores /= np.array([len(p) - 1 for p in e.paths])
            a = (
                1 + np.argmax(np.where(mask[1:], scores, -np.inf))
                if mask[1:].any()
                else 0
            )
        else:
            a = int(
                policy.predict(obs, deterministic=True, action_masks=mask)[0].item()
            )
        obs, r, done, trunc, _ = env.step(a)
        total += r
        if done or trunc:
            return total


def save(path, rows):
    # The history in the ZIP remains the source of truth if a report is interrupted.
    csv_text = io.StringIO(newline="")
    out = csv.DictWriter(csv_text, fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
    data = csv_text.getvalue().encode("utf-8")
    retry_io(lambda: path.write_bytes(data))


def train(city, stage, arch, seed, epochs, root):
    graph = arch == "gnn"
    raw = ZoningEnv if stage == "zoning" else TransitEnv
    env, test = [Features(raw(city), graph) for _ in range(2)]
    run = root / f"{stage}_{arch}_{seed}"
    run.mkdir(exist_ok=True)
    steps = 512 if stage == "zoning" else 256
    params = dict(
        n_steps=steps,
        n_epochs=5,
        batch_size=64,
        gamma=0.8,
        learning_rate=0.003,
        ent_coef=0.01,
        device="cpu",
        seed=seed,
    )
    meta = dict(
        stage=stage, policy=arch, data_label=city.cfg.data_label, **asdict(city.cfg), **params
    )
    ck = latest_checkpoint(run, meta)
    if ck is not None:
        model = retry_io(lambda: MaskablePPO.load(ck, env=env, device="cpu"))
        print(f"Resuming {run.name} at {len(model.history)}/{epochs} from {ck.name}", flush=True)
        if model.run_meta != meta:
            raise ValueError("Use a different --out for a changed configuration")
    else:
        opts = dict(net_arch=[48, 32])
        if graph:
            opts["features_extractor_class"] = GridSAGE
        model = MaskablePPO("MlpPolicy", env, policy_kwargs=opts, **params)
        model.run_meta, model.history = meta, []
    for epoch in range(len(model.history), epochs):
        model.learn(total_timesteps=steps, reset_num_timesteps=False)
        score = play(test, model, seed)
        model.history.append(
            dict(**meta, epoch=epoch + 1, steps=model.num_timesteps, reward=score)
        )
        save_checkpoint(model, run)
        print(f"{run.name} update {epoch + 1}/{epochs}", flush=True)
        save(run / "learning.csv", model.history)
    save(run / "learning.csv", model.history)
    print(run, model.history[-1]["reward"], flush=True)
    return model, model.history


def run(cfg, root, epochs=8, seeds=3):
    torch.set_num_threads(1)
    root.mkdir(parents=True, exist_ok=True)
    city = City(cfg)
    import hashlib

    digest = hashlib.sha256(city.nodes.tobytes() + city.water.tobytes()).hexdigest()
    config = json.dumps(dict(**asdict(cfg), inputs=digest), indent=2)
    file = root / "config.json"
    if file.exists() and file.read_text() != config:
        raise ValueError("Choose another output directory for changed inputs")
    if not file.exists():
        retry_io(lambda: file.write_text(config))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    rows = []
    for ax, (stage, raw, policies) in zip(
        axes,
        [
            ("zoning", ZoningEnv, ["random", "rule", "anneal"]),
            ("transit", TransitEnv, ["random", "greedy", "shortest"]),
        ],
    ):
        env = raw(city)
        for p in policies:
            for seed in range(5):
                rows.append(
                    dict(
                        stage=stage,
                        policy=p,
                        seed=seed,
                        reward=play(env, p, seed),
                        data_label=cfg.data_label,
                        **asdict(cfg),
                    )
                )
        base = np.mean(
            [
                r["reward"]
                for r in rows
                if r["stage"] == stage and r["policy"] == "random"
            ]
        )
        ax.axhline(base, color="gray", ls="--", label="Random mean")
        for arch, color in [("mlp", "#007a71"), ("gnn", "#9c4593")]:
            for seed in range(seeds):
                model, history = train(city, stage, arch, seed, epochs, root)
                ax.plot(
                    [r["steps"] for r in history],
                    [r["reward"] for r in history],
                    color=color,
                    alpha=0.75,
                    label=arch.upper() if not seed else None,
                )
                rows.append(
                    dict(
                        stage=stage,
                        policy=arch,
                        seed=seed,
                        reward=history[-1]["reward"],
                        data_label=cfg.data_label,
                        **asdict(cfg),
                    )
                )
                save(root / "scores.csv", rows)
        ax.set(
            title=f"{stage.title()} | {cfg.embedding_source} | synthetic rewards",
            xlabel="Training steps",
            ylabel="Evaluation return",
        )
        ax.legend()
    retry_io(lambda: fig.savefig(root / "curves.png", dpi=160))
    plt.close(fig)
    summary = []
    for stage, p in sorted(set((r["stage"], r["policy"]) for r in rows)):
        v = [r["reward"] for r in rows if (r["stage"], r["policy"]) == (stage, p)]
        summary.append(
            dict(
                stage=stage,
                policy=p,
                n=len(v),
                mean=np.mean(v),
                std=np.std(v),
                data_label=cfg.data_label,
            )
        )
    save(root / "summary.csv", summary)
    print((root / "summary.csv").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key, value in asdict(Config()).items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    ap.add_argument("--out", type=Path, default=Path("outputs/member3"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    if min(a.epochs, a.seeds) < 1:
        ap.error("epochs and seeds must be positive")
    run(
        Config(**{k: getattr(a, k) for k in asdict(Config())}), a.out, a.epochs, a.seeds
    )
