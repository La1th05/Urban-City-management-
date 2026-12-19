"""Acceptance tests for the Task 4 experiment harness."""

from __future__ import annotations

import csv
import tempfile
import warnings
from pathlib import Path

import numpy as np

from experiments.config import ExperimentConfig
from experiments.logger import load_results_csv
from experiments.plots import plot_bar_with_errorbars, plot_learning_curves
from experiments.runner import default_stage34_configs, run_suite


def check_config_validation() -> None:
    try:
        ExperimentConfig("bad", "pricing", "Pricing: Fixed", data_label="fake")
        raise AssertionError("Invalid data_label should raise ValueError.")
    except ValueError:
        pass

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ExperimentConfig(
            "stub_check", "pricing", "Pricing: Fixed", data_label="synthetic", embedding_source="stub"
        )
        assert any("random noise" in str(w.message) for w in caught)


def check_reproducibility_and_resume() -> None:
    configs = default_stage34_configs()
    with tempfile.TemporaryDirectory() as tmp:
        dir_a = Path(tmp) / "run_a"
        dir_b = Path(tmp) / "run_b"

        sum_a, csv_a, sum_csv_a = run_suite(configs, output_dir=dir_a, resume=False)
        sum_b, csv_b, _ = run_suite(configs, output_dir=dir_b, resume=False)

        assert len(load_results_csv(csv_a)) == 25
        assert len(load_results_csv(csv_b)) == 25
        for sa, sb in zip(sum_a, sum_b):
            assert sa["policy_name"] == sb["policy_name"]
            assert sa["n_seeds"] == 5
            assert abs(sa["return_mean"] - sb["return_mean"]) < 1e-6
            assert abs(sa["return_std"] - sb["return_std"]) < 1e-6

        # Manual NumPy check on Pricing: Fixed
        rows_fixed = [
            float(r["episode_return"])
            for r in load_results_csv(csv_a)
            if r["policy_name"] == "Pricing: Fixed"
        ]
        target = next(s for s in sum_a if s["policy_name"] == "Pricing: Fixed")
        assert abs(target["return_mean"] - float(np.mean(rows_fixed))) < 1e-6
        assert abs(target["return_std"] - float(np.std(rows_fixed, ddof=0))) < 1e-6

        # Resume must not create duplicate rows
        run_suite(configs, output_dir=dir_a, resume=True)
        assert len(load_results_csv(csv_a)) == 25

        # Config JSON roundtrip
        cfg_path = Path(tmp) / "sample_cfg.json"
        configs[0].save_json(cfg_path)
        reloaded = ExperimentConfig.load_json(cfg_path)
        assert reloaded == configs[0]

        # Bar plot from logged summary CSV
        bar_png = Path(tmp) / "bar.png"
        plot_bar_with_errorbars(sum_csv_a, bar_png, title="Test Bar", stage_filter="pricing")
        assert bar_png.exists() and bar_png.stat().st_size > 0


def check_learning_curve_plot_from_csv() -> None:
    """Test learning-curve plotting in a temp folder without polluting outputs/."""
    with tempfile.TemporaryDirectory() as tmp:
        curve_csv = Path(tmp) / "curves.csv"
        with curve_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["variant", "seed", "env_step", "eval_return", "data_label"])
            for seed in (0, 1, 2):
                for step in (0, 100, 200):
                    writer.writerow(["variant_a", seed, step, 0.2 + step / 1000.0 + 0.02 * seed, "synthetic"])
                    writer.writerow(["variant_b", seed, step, 0.1 + step / 800.0 - 0.01 * seed, "synthetic"])
        png_path = Path(tmp) / "curves.png"
        plot_learning_curves(curve_csv, png_path, title="Unit Test Curves")
        assert png_path.exists() and png_path.stat().st_size > 0


def main() -> None:
    check_config_validation()
    print("[PASS] Config provenance and stub-warning checks passed.")
    check_reproducibility_and_resume()
    print("[PASS] Reproducibility, resume, aggregation, and bar-plot checks passed.")
    check_learning_curve_plot_from_csv()
    print("[PASS] Learning-curve CSV plotting check passed.")


if __name__ == "__main__":
    main()
