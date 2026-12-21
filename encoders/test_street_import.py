"""python -m unittest encoders.test_street_import"""

import unittest

import numpy as np

from encoders.map_adapter import OUTSIDE, STREET, TERRAIN, WATER, adapt, remove_specks, street_links


def blank(h=300, w=300):
    return np.full((h, w), TERRAIN, dtype=np.int64)


def links(edge_index):
    return {tuple(e) for e in edge_index.T.tolist()}


class StreetImportTest(unittest.TestCase):
    def test_thin_road_links_every_block_it_crosses(self):
        # One app cell wide road through 15 x 15 blocks covers only 1/15 = 6.7% of each block:
        # the old 15% share rule found no street cells; border crossings link the whole road.
        ch = blank()
        ch[:, 7] = STREET                                   # vertical road inside coarse column 0
        ch[157, :] = STREET                                 # horizontal road inside coarse row 10
        city = adapt(ch, 2.0, 20, 20)
        e = links(city["edge_index"])
        for R in range(19):
            self.assertIn((R * 20, (R + 1) * 20), e)        # down column 0
        for C in range(19):
            self.assertIn((10 * 20 + C, 10 * 20 + C + 1), e)  # along row 10
        self.assertEqual(len(e), 2 * (19 + 19))             # nothing else, both directions
        self.assertTrue(city["street"][:, 0].all() and city["street"][10, :].all())

    def test_width_does_not_change_the_graph(self):
        thin, wide = blank(), blank()
        thin[100, :] = STREET
        wide[98:103, :] = STREET
        self.assertEqual(links(adapt(thin, 2.0, 20, 20)["edge_index"]),
                         links(adapt(wide, 2.0, 20, 20)["edge_index"]))

    def test_jpeg_specks_are_removed_roads_kept(self):
        ch = blank()
        ch[10, 10] = ch[10, 11] = STREET                    # 2-cell speck
        ch[200, :] = STREET                                 # real road
        out = remove_specks(ch)
        self.assertEqual(out[10, 10], TERRAIN)
        self.assertTrue((out[200, :] == STREET).all())

    def test_no_links_into_water_or_outside(self):
        ch = blank(40, 40)
        ch[5, :] = STREET
        blocked = np.zeros((4, 4), bool)
        blocked[0, 3] = True
        e = links(street_links(ch, 4, 4, blocked))
        self.assertIn((0, 1), e)
        self.assertNotIn((2, 3), e)
        ch[:20, :] = WATER
        ch[20:, 30:] = OUTSIDE
        self.assertEqual(adapt(ch, 2.0, 4, 4)["edge_index"].shape[1], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
