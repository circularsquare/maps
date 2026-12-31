"""Which region each station of a country network is in (architecture.md, Real networks)."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_regions


class RealRegionsTest(unittest.TestCase):
    def setUp(self):
        from shapely.geometry import box
        # "b" overlaps "a" between 120.9 and 121
        found = [box(120, 23, 121, 24), box(120.9, 23, 122, 24)], ["a", "b"], None
        patcher = patch.object(real_regions.outlines, "outlines", return_value=found)
        patcher.start()
        self.addCleanup(patcher.stop)

    def node(self, name, lon, lat):
        x, y = real_regions.mercator(lon, lat)
        return {"name": name, "x": x, "y": y}

    def test_every_station_is_in_one_region(self):
        nodes = [self.node("in a", 120.5, 23.5), self.node("in b", 121.5, 23.5), self.node("in both", 120.95, 23.5),
                 self.node("past b", 122.1, 23.9), self.node("past a", 119.8, 23.1), {"x": 0, "y": 0}]
        places = [list(real_regions.real_names.station_key(n)[1:]) for n in nodes[:5]]
        self.assertEqual(real_regions.build(nodes, ["a", "b"]),
                         {"a": [places[0], places[2], places[4]], "b": [places[1], places[3]]})

    def test_no_two_stations_at_one_place(self):
        with self.assertRaisesRegex(ValueError, "one place"):
            real_regions.build([self.node("one", 120.5, 23.5), self.node("two", 120.5, 23.5)], ["a", "b"])

    def test_a_region_without_an_outline_stops_it(self):
        with self.assertRaisesRegex(ValueError, "no outline for c"):
            real_regions.build([], ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
