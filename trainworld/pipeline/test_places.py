"""T-5626: a place area's centre comes out of an outline that is not a valid polygon."""
import os
import sys
import unittest

from shapely import make_valid
from shapely.geometry import MultiPolygon, Point, Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import places


class AreaCentre(unittest.TestCase):
    def test_self_intersecting_outline(self):
        # a bowtie: the box centre is the crossing point, not inside, so polylabel runs
        bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])
        for geom in (bowtie, MultiPolygon([bowtie])):
            self.assertFalse(geom.is_valid)
            self.assertTrue(make_valid(geom).intersects(Point(places.area_centre(geom))))

    def test_outline_with_no_area(self):
        line = Polygon([(0, 0), (1, 0), (1, 1), (1, 0)])
        self.assertTrue(make_valid(line).distance(Point(places.area_centre(line))) < 1e-9)


if __name__ == "__main__":
    unittest.main()
