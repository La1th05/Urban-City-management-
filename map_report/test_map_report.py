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
        self.assertEqual(len(pngs), 7, pngs)
        s = json.loads((out / "summary.json").read_text())
        for key in ("zoning/anneal", "zoning/mlp", "zoning/gnn", "transit/greedy", "transit/mlp"):
            self.assertIn(key, s["stage3"])
        opt = s["transit_optimum"]["reward"]
        for p in ("greedy", "shortest", "random", "mlp", "gnn"):
            self.assertLessEqual(s["stage3"][f"transit/{p}"]["mean"], opt + 1e-6, p)
        for f in ("stage3_scores.csv", "stage4_scores.csv", "equity.csv", "integrated.csv", "map_city.npz"):
            self.assertTrue((out / f).exists(), f)


if __name__ == "__main__":
    unittest.main(verbosity=2)
