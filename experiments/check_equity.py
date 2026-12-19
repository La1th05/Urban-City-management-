"""Acceptance tests for district equity metrics, Gini math, and CSV plotting."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from agents.stage34_sim import StandInSimulator
from experiments.config import get_grid_settings
from experiments.equity import (
    compute_district_equity,
    compute_gini,
    compute_hansen_accessibility,
    evaluate_baseline_equity,
    make_quadrant_districts,
)


def check_gini_math() -> None:
    assert abs(compute_gini(np.array([10.0, 10.0, 10.0, 10.0])) - 0.0) < 1.0e-6
    assert abs(compute_gini(np.array([0.0, 0.0, 0.0, 1.0])) - 0.75) < 1.0e-6
    assert abs(compute_gini(np.array([5.0, 5.0]), weights=np.array([0.2, 0.8])) - 0.0) < 1.0e-6
    assert compute_gini(np.array([0.0, 0.0])) == 0.0
    low_ineq = compute_gini(np.array([4.0, 5.0, 5.0, 6.0]))
    high_ineq = compute_gini(np.array([1.0, 1.0, 1.0, 17.0]))
    assert high_ineq > low_ineq


def check_district_equity_alignment() -> None:
    grid = get_grid_settings()
    h, w = grid["H"], grid["W"]
    dmap = make_quadrant_districts(h, w)
    assert dmap.shape == (h, w) and dmap.dtype == np.int64
    assert set(np.unique(dmap).tolist()) == {0, 1, 2, 3}

    sim = StandInSimulator()
    state = sim.make_dummy_city(seed=42)
    _, sim_stats = sim.evaluate_pricing(state, state.fare, state.congestion_charge)
    acc = compute_hansen_accessibility(state)
    assert acc.shape == (h, w) and acc.dtype == np.float32
    assert np.all(np.isfinite(acc)) and np.all(acc[state.water] == 0.0)

    rep1 = compute_district_equity(state, sim=sim, data_label="synthetic")
    rep2 = compute_district_equity(state, sim=sim, data_label="synthetic")
    assert rep1 == rep2
    assert 0.0 <= rep1["accessibility_gini"] <= 1.0
    assert 0.0 <= rep1["burden_gap"] <= 1.0
    assert abs(rep1["burden_gap"] - sim_stats["burden_gap"]) < 1.0e-5
    assert len(rep1["per_district"]) == 4


def check_baseline_equity_export() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        sum_csv, dist_csv, fig_path = evaluate_baseline_equity(seeds=(0, 1), output_dir=tmp)
        assert sum_csv.exists() and sum_csv.stat().st_size > 0
        assert dist_csv.exists() and dist_csv.stat().st_size > 0
        assert fig_path.exists() and fig_path.stat().st_size > 0


def main() -> None:
    check_gini_math()
    print("[PASS] Gini math checks passed.")
    check_district_equity_alignment()
    print("[PASS] District partition, Hansen access, and burden-gap alignment passed.")
    check_baseline_equity_export()
    print("[PASS] Equity CSV export and plotting checks passed.")


if __name__ == "__main__":
    main()
