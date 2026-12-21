"""Stage 4 on one map's handoff city: PPO vs Member 4's baselines, plus district equity.

Member 4's trainer (agents/train_ppo.py) always builds a fresh dummy city per episode, so this
module trains sb3-contrib MaskablePPO directly on PricingEnv / MaintenanceEnv with
initial_state = the handoff from Stage 3. The environments, rewards, baselines and equity
metrics are Member 4's code, unchanged.
"""

from __future__ import annotations

import numpy as np

from agents.maintenance_baselines import (
    DoNothingMaintenancePolicy,
    FixedScheduleMaintenancePolicy,
    WorstFirstMaintenancePolicy,
)
from agents.maintenance_env import MaintenanceEnv
from agents.pricing_baselines import FixedPricePolicy, GridSearchPricingPolicy
from agents.pricing_env import PricingEnv
from agents.stage34_sim import Stage34Config
from experiments.equity import compute_district_equity

EVAL_SEEDS = (0, 1, 2, 3, 4)


class RandomPolicy:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, env):
        if isinstance(env, PricingEnv):
            return self.rng.integers(env.action_space.nvec)
        return int(self.rng.choice(np.flatnonzero(env.action_masks())))


class PPOPolicy:
    def __init__(self, model):
        self.model = model

    def act(self, env):
        a, _ = self.model.predict(env._get_obs(), deterministic=True, action_masks=env.action_masks())
        return a if isinstance(env, PricingEnv) else int(a)


def episode(make_env, policy, seed):
    env = make_env()
    env.reset(seed=seed)
    total, done, trace = 0.0, False, []
    while not done:
        _, r, term, trunc, info = env.step(policy.act(env))
        total += float(r)
        trace.append(info)
        done = bool(term or trunc)
    return total, env, trace


def train(make_env, seed, updates, n_steps, label, curves, progress):
    import torch
    from sb3_contrib import MaskablePPO

    torch.set_num_threads(1)
    model = MaskablePPO("MlpPolicy", make_env(), n_steps=n_steps, batch_size=32, n_epochs=5, gamma=0.95,
                        learning_rate=3e-3, ent_coef=0.01, policy_kwargs=dict(net_arch=[64, 64]),
                        seed=seed, device="cpu", verbose=0)
    for u in range(updates):
        model.learn(total_timesteps=n_steps, reset_num_timesteps=False)
        ret = np.mean([episode(make_env, PPOPolicy(model), s)[0] for s in EVAL_SEEDS])
        curves.append(dict(stage=label, policy="ppo", seed=seed, steps=model.num_timesteps, reward=float(ret)))
        progress(u + 1)
    return model


def run(state, seeds=3, updates=20, progress=lambda f, t: None):
    cfg = Stage34Config(data_label="synthetic")
    state.validate()
    envs = {
        "pricing": lambda: PricingEnv(config=cfg, initial_state=state),
        "maintenance": lambda: MaintenanceEnv(config=cfg, initial_state=state),
    }
    baselines = {
        "pricing": {"Fixed": lambda s: FixedPricePolicy(2, 2), "Grid search": lambda s: GridSearchPricingPolicy(),
                    "Random": RandomPolicy},
        "maintenance": {"Do nothing": lambda s: DoNothingMaintenancePolicy(),
                        "Fixed schedule": lambda s: FixedScheduleMaintenancePolicy(2),
                        "Worst first": lambda s: WorstFirstMaintenancePolicy(), "Random": RandomPolicy},
    }
    n_steps = {"pricing": 64, "maintenance": 128}
    scores, curves, equity, districts = [], [], [], []
    total_jobs, done_jobs = 2 * seeds * updates, 0

    def tick(stage, sd):
        def f(u):
            progress((done_jobs + u) / total_jobs, f"Training {stage} PPO seed {sd}, update {u}/{updates}")
        return f

    for stage, make_env in envs.items():
        policies = {name: [mk(sd) for sd in EVAL_SEEDS] for name, mk in baselines[stage].items()}
        policies["PPO"] = []
        for sd in range(seeds):
            model = train(make_env, sd, updates, n_steps[stage], stage, curves, tick(stage, sd))
            done_jobs += updates
            policies["PPO"].append(PPOPolicy(model))
        for name, pols in policies.items():
            for i, pol in enumerate(pols):
                # baselines: one run per eval seed; PPO: each trained seed on every eval seed
                evals = [EVAL_SEEDS[i]] if name != "PPO" else EVAL_SEEDS
                for es in evals:
                    ret, env, trace = episode(make_env, pol, es)
                    eq = compute_district_equity(env.state, sim=env.sim, data_label="synthetic")
                    row = dict(stage=stage, policy=name, seed=i, eval_seed=es, reward=ret)
                    if stage == "pricing":
                        row.update(fare=trace[-1]["fare"], congestion_charge=trace[-1]["congestion_charge"])
                    else:
                        row.update(repairs=sum(t["step_cost"] > 0 for t in trace),
                                   spent=float(sum(t["step_cost"] for t in trace)))
                    scores.append(row)
                    equity.append(dict(stage=stage, policy=name, seed=i, eval_seed=es,
                                       gini=eq["accessibility_gini"], burden_gap=eq["burden_gap"],
                                       access_gap=eq["accessibility_gap_norm"],
                                       transit_share=eq["transit_share"],
                                       condition=eq["mean_asset_condition"]))
                    for d in eq["per_district"]:
                        districts.append(dict(stage=stage, policy=name, district=d["district_name"],
                                              accessibility=d["accessibility_mean"],
                                              burden=d["burden_ratio"]))
    return dict(scores=scores, curves=curves, equity=equity, districts=districts)
