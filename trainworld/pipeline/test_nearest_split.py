"""T-6853: land no unit covers is cut among the units beside it, each part to its nearest unit, so a coastal sliver
running past several units is shared out along the coast (Lebanon's went whole to Tyre)."""
import unittest

from shapely.geometry import MultiPolygon, box

import plan_sources as ps

X0, Y0 = 1_000_000.0, 5_000_000.0  # Mollweide metres
KM = 1000.0


def rect(a, b, c, d):
    return box(X0 + a * KM, Y0 + c * KM, X0 + b * KM, Y0 + d * KM)


class NearestSplit(unittest.TestCase):
    def test_sliver_along_two_units_splits_at_their_border(self):
        # units A and B side by side, a 1 km sliver along both their coasts, A's longer
        a, b = rect(0, 30, 0, 10), rect(30, 40, 0, 10)
        got = ps.nearest_split(rect(0, 40, 10, 11), [a, b])
        self.assertAlmostEqual(got[0].area / 1e6, 30.0, delta=0.6)
        self.assertAlmostEqual(got[1].area / 1e6, 10.0, delta=0.6)
        self.assertAlmostEqual((got[0].area + got[1].area) / 1e6, 40.0, delta=0.01)

    def test_far_unit_gets_nothing(self):
        a, b = rect(0, 10, 0, 10), rect(0, 10, 20, 30)
        got = ps.nearest_split(rect(0, 10, 10, 11), [a, b])
        self.assertAlmostEqual(got[0].area / 1e6, 10.0, delta=0.01)
        self.assertTrue(got[1] is None or got[1].is_empty)


    def test_box_keeps_only_near_borders_and_shares_all_land(self):
        # A runs 500 km past the box; B is two parts, one far off; the box is the piece's bounds plus 1 km
        a = rect(-500, 20, 0, 10)
        b = MultiPolygon([rect(20, 40, 0, 10), rect(300, 310, 0, 10)])
        z = rect(0, 40, 10, 11)
        box_ = (X0 - 1 * KM, Y0 + 9 * KM, X0 + 41 * KM, Y0 + 12 * KM)
        got = ps.nearest_split(z, [a, b], box_)
        self.assertAlmostEqual(got[0].area / 1e6, 20.0, delta=0.6)
        self.assertAlmostEqual(got[1].area / 1e6, 20.0, delta=0.6)
        self.assertAlmostEqual((got[0].area + got[1].area) / 1e6, z.area / 1e6, delta=0.01)
        self.assertLess(got[0].intersection(got[1]).area, 1.0)


if __name__ == "__main__":
    unittest.main()
