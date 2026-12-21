"""python -m unittest encoders.test_plan_grid   (from the repository root)

Planning grid with the map's own aspect ratio, and painting a plan back at the app grid's size."""

import unittest

import numpy as np

from encoders.map_adapter import (
    GREEN, HOUSE, OUTSIDE, PLAN_TO_APP_LABEL, STREET, TERRAIN, WATER, adapt, coarsen, paint_plan,
    painted_cells, plan_grid,
)


class PlanGridTest(unittest.TestCase):
    def test_aspect_ratio_and_size(self):
        H, W = plan_grid(200, 300)
        self.assertEqual((H, W), (16, 24))                 # 300 x 200 import -> 24 wide, 16 high
        self.assertAlmostEqual((200 / H) / (300 / W), 1.0, delta=0.05)  # square blocks
        self.assertEqual(plan_grid(150, 150), (20, 20))    # a square map keeps 20 x 20
        H, W = plan_grid(200, 300, 1200)
        self.assertTrue(1100 <= H * W <= 1300, (H, W))
        self.assertEqual(plan_grid(10, 600, 400)[0], 4)    # never thinner than 4 cells

    def test_adapt_on_a_wide_grid(self):
        ch = np.full((200, 300), TERRAIN)
        ch[100, :] = STREET
        H, W = plan_grid(200, 300)
        c = adapt(ch, 2.0, H, W)
        self.assertEqual(c["land_use"].shape, (H, W))
        self.assertEqual(tuple(c["fine_shape"]), (200, 300))
        self.assertEqual(c["edge_index"].shape[1], 2 * (W - 1))  # the road links its whole row

    def test_paint_plan_is_full_size_and_keeps_streets_water_outside(self):
        h, w, H, W = 200, 300, 16, 24
        ch = np.full((h, w), TERRAIN)
        ch[50, :] = STREET
        ch[:, :10] = WATER
        ch[190:, :] = OUTSIDE
        plan = np.arange(H * W).reshape(H, W) % 5
        blocked = np.zeros((H, W), bool)
        blocked[0, W - 1] = True
        z = paint_plan(ch, plan, blocked)
        self.assertEqual(z.shape, (h, w))
        self.assertTrue((z[50, 10:] == -1).all())           # street kept
        self.assertTrue((z[:190, :10] == -1).all())         # water kept
        self.assertTrue((z[190:, :] == -1).all())           # outside kept
        self.assertTrue((z[:12, 290:] == -1).all())         # blocked block kept
        # every other app cell takes the zone of the block coarsen() puts it in
        frac = coarsen(np.where(z >= 0, HOUSE, GREEN), H, W)
        rb, cb = (np.arange(h) * H) // h, (np.arange(w) * W) // w
        r, c = 120, 150
        self.assertEqual(z[r, c], plan[rb[r], cb[c]])
        self.assertEqual(frac.shape, (H, W, frac.shape[2]))

    def test_painted_cells_keep_names(self):
        cells = [["Street"] * 30] + [["Terrain"] * 30 for _ in range(19)]
        plan = np.zeros((4, 6), np.int64)
        out = painted_cells(cells, plan, np.zeros((4, 6), bool))
        self.assertEqual((len(out), len(out[0])), (20, 30))
        self.assertEqual(out[0][0], "Street")
        self.assertEqual(out[10][10], PLAN_TO_APP_LABEL[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
