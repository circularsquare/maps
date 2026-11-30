"""T-5059: a zone is one piece of land when its units touch, or face each other across water; a unit ringed by another
row's land is apart, even when a line to a far unit of its own zone runs mostly over that zone's land."""
import unittest

from shapely.geometry import box

import world_plan as wp

X0, Y0 = 1_000_000.0, 5_000_000.0  # Mollweide metres, about 12 E 45 N
KM = 1000.0


def strip(a, b):
    return box(X0 + a * KM, Y0, X0 + b * KM, Y0 + 10 * KM)


class Pieces(unittest.TestCase):
    def test_unit_ringed_by_other_land_is_apart(self):
        # A and B touch; C lies 2 km past B with another row's land X between: the line A-C is 10 of its 12 km
        # over B, which must not dilute X's 2 km
        own = {"A": strip(0, 10), "B": strip(10, 20), "C": strip(22, 30)}
        land = wp.Land(list(own.items()) + [("X", strip(20, 22))])
        got = wp.land_pieces(own, land)
        self.assertEqual(sorted(map(sorted, got)), [["A", "B"], ["C"]])

    def test_island_across_water_joins(self):
        own = {"A": strip(0, 10), "B": strip(10, 20), "D": strip(25, 30)}
        land = wp.Land(list(own.items()))
        self.assertEqual(len(wp.land_pieces(own, land)), 1)

    def test_islet_of_another_row_in_the_strait_joins(self):
        # 10 km of water with another row's 1 km islet in it: under LAND_CROSS of the crossing
        own = {"A": strip(0, 10), "B": strip(10, 20), "D": strip(30, 40)}
        land = wp.Land(list(own.items()) + [("I", strip(24, 25))])
        self.assertEqual(len(wp.land_pieces(own, land)), 1)


if __name__ == "__main__":
    unittest.main()
