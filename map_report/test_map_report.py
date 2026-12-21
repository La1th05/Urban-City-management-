"""python -m unittest map_report.test_map_report   (from the repository root, with .env present)"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


def make_grid(seed=0, n=60):
    rng = np.random.default_rng(seed)
    g = np.full((n, n), "Terrain", dtype=object)
    for k in range(4, n, 10):
        g[k:k + 2, :] = "Street"
        g[:, k:k + 2] = "Street"
    for _ in range(12):
        r, c = rng.integers(0, n - 6, 2)
        g[r:r + 5, c:c + 5] = rng.choice(["House", "Commercial", "Green", "Building"])
    g[30:33, :] = "Water"
    return {"meters_per_cell": 2, "cells": g.tolist()}


class MapReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.grid = self.root / "test map.json"
        self.grid.write_text(json.dumps(make_grid()))

    def tearDown(self):
        self.tmp.cleanup()

    def test_folder_name_follows_map_content(self):
        from map_report.run import map_name

        a = map_name(self.grid)
        self.assertTrue(a.startswith("test_map-"))
        self.assertEqual(a, map_name(self.grid))            # same map -> same folder (resume)
        other = self.root / "test map.json"
        changed = make_grid()
        changed["cells"][0][0] = "Green"
        other.write_text(json.dumps(changed))
        self.assertNotEqual(a, map_name(other))             # edited map -> new folder

    def test_end_to_end_smallest_run(self):
        from map_report.run import generate

        out = generate(self.grid, self.root / "maps", seeds=1, epochs=1, stage4_updates=1)
        pngs = sorted(p.name for p in (out / "plots").glob("*.png"))
        self.assertEqual(len(pngs), 9, pngs)
        self.assertIn("08_map_vs_synthetic.png", pngs)
        self.assertIn("09_zoning_full_size.png", pngs)
        # planning grid keeps the 60 x 60 map's shape; the zoning comes back at 60 x 60
        self.assertTrue(out.name.endswith("_plan20x20"), out.name)
        full = json.loads((out / "zoning_full_mlp.json").read_text())["cells"]
        self.assertEqual((len(full), len(full[0])), (60, 60))
        self.assertTrue((out / "map_grid.json").exists())
        self.assertTrue((out / "comparison.csv").exists())
        self.assertEqual(len(list((self.root / "maps" / "_synthetic_city0").glob("*/results.json"))), 1)
        # A second map reuses the cached synthetic run instead of retraining it.
        from map_report import run as run_mod
        calls = []
        real = run_mod.evaluate_city
        run_mod.evaluate_city = lambda *a, **k: calls.append(a[1]) or real(*a, **k)
        try:
            other = self.root / "other.json"
            other.write_text(json.dumps(make_grid(seed=1)))
            generate(other, self.root / "maps", seeds=1, epochs=1, stage4_updates=1)
        finally:
            run_mod.evaluate_city = real
        self.assertEqual(len(calls), 1, calls)  # only the new map, not the synthetic city
        s = json.loads((out / "summary.json").read_text())
        for key in ("zoning/anneal", "zoning/mlp", "zoning/gnn", "transit/greedy", "transit/mlp"):
            self.assertIn(key, s["stage3"])
        opt = s["transit_optimum"]["reward"]
        for p in ("greedy", "shortest", "random", "mlp", "gnn"):
            self.assertLessEqual(s["stage3"][f"transit/{p}"]["mean"], opt + 1e-6, p)
        for f in ("stage3_scores.csv", "stage4_scores.csv", "equity.csv", "integrated.csv", "map_city.npz"):
            self.assertTrue((out / f).exists(), f)


class WideMapTest(unittest.TestCase):
    def test_wide_map_plans_on_its_own_shape_and_synthetic_stays_20x20(self):
        import os

        from map_report.run import generate

        g = make_grid()
        g["cells"] = [row + row[:30] for row in g["cells"][:40]]       # 40 x 90 app cells
        with tempfile.TemporaryDirectory() as d:
            grid = Path(d) / "wide.json"
            grid.write_text(json.dumps(g))
            out = generate(grid, Path(d) / "maps", seeds=1, epochs=1, stage4_updates=1)
            s = json.loads((out / "summary.json").read_text())
            H, W = s["settings"]["plan_grid"]
            self.assertEqual(s["settings"]["app_grid"], [40, 90])
            self.assertGreater(W, 2 * H)                               # wide, not 20 x 20
            self.assertEqual(np.load(out / "runs" / "handoff_mlp_0.npz")["land_use"].shape, (H, W))
            full = json.loads((out / "zoning_full_gnn.json").read_text())["cells"]
            self.assertEqual((len(full), len(full[0])), (40, 90))
            syn = next((Path(d) / "maps" / "_synthetic_city0").glob("*/runs/handoff_mlp_0.npz"))
            self.assertEqual(np.load(syn)["land_use"].shape, (20, 20))    # .env size
            self.assertNotIn("H", {k for k in os.environ if k in ("H", "W") and os.environ[k] != "20"})


class ComparisonScaleTest(unittest.TestCase):
    """compare.compare(): per-city scale, 0 = random mean, 100 = reference."""

    @staticmethod
    def result(rand, anneal, mlp, opt, flat=False):
        rows = [dict(stage="zoning", policy="random", reward=r) for r in rand]
        rows += [dict(stage="zoning", policy="anneal", reward=a) for a in anneal]
        rows += [dict(stage="zoning", policy="mlp", reward=m) for m in mlp]
        rows += [dict(stage="transit", policy="random", reward=0.0), dict(stage="transit", policy="mlp", reward=opt / 2)]
        st4 = [dict(stage="pricing", policy="Random", reward=1.0), dict(stage="pricing", policy="Grid search", reward=3.0),
               dict(stage="pricing", policy="PPO", reward=2.5)]
        st4 += [dict(stage="maintenance", policy=p, reward=4.0 + (0.0 if flat else i))
                for i, p in enumerate(["Random", "Worst first", "PPO"])]
        return dict(rows=rows, opt=opt, stage4=st4)

    def test_scaling_and_skipping(self):
        from map_report.compare import compare

        mine = self.result([10, 30], [120, 120], [70, 120], opt=4.0, flat=True)
        syn = self.result([0, 0], [1000, 1000], [500, 500], opt=1.0)
        t = {(r["stage"], r["policy"]): r for r in compare(mine, syn)}
        z = t["zoning", "mlp"]
        self.assertAlmostEqual(z["map_pct"], 75.0)             # (70-20)/100 and (120-20)/100 -> 50, 100
        self.assertAlmostEqual(z["map_pct_sd"], 25.0)
        self.assertAlmostEqual(z["synthetic_pct"], 50.0)       # same share, 100x bigger raw rewards
        self.assertAlmostEqual(z["gap_pct_points"], 25.0)
        self.assertAlmostEqual(t["transit", "mlp"]["map_pct"], 50.0)  # reference = exact optimum
        self.assertAlmostEqual(t["pricing", "PPO"]["map_pct"], 75.0)
        self.assertTrue(np.isnan(t["maintenance", "PPO"]["map_pct"]))  # flat on this map: no scale
        self.assertFalse(np.isnan(t["maintenance", "PPO"]["synthetic_pct"]))

    def test_plot_skips_unscaled_stage(self):
        from map_report.compare import compare, plot

        table = compare(self.result([0], [10], [5], 1.0, flat=True), self.result([0], [10], [8], 1.0))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.png"
            plot(table, dict(name="This map", buildable_cells=1, street_links=2, routes_on="imported streets"),
                 dict(name="Synthetic", buildable_cells=3, street_links=None, routes_on="land grid"), f, 1, 1)
            self.assertGreater(f.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
