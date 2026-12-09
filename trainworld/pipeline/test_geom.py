"""T-5795: geom.py's set operations answer where GEOS refuses (an invalid operand, T-5606; nearly coincident edges,
T-5609) and keep an area's result polygons only (T-5657), leaving lines and points as GEOS gives them."""
import unittest

import shapely
from shapely import wkt
from shapely.geometry import LineString, box

import geom

# two parts overlapping without a node where their edges cross: plain GEOS overlay refuses it
LAND = wkt.loads("MULTIPOLYGON (((0 0, 2 0, 2 2, 0 2, 0 0)), ((1 1, 3 1, 3 3, 1 3, 1 1)))")


class Refused(unittest.TestCase):
    def test_invalid_operand_is_made_valid_and_asked_again(self):
        cut = box(1.5, -1, 4, 0.5)
        with self.assertRaises(shapely.errors.GEOSException):
            LAND.difference(cut)
        got = geom.overlay(LAND, "difference", cut)
        self.assertTrue(got.is_valid)
        self.assertAlmostEqual(got.area, geom.polygonal(LAND).difference(cut).area, places=9)

    # Al-Kut's outline and its neighbour Ali Al-Gharbi (row akl), both valid, clipped to 0.003 degree around where
    # GEOS 3.11 raised "side location conflict" on `g.intersects(whole)` in build
    AKL = wkt.loads("POLYGON ((46.55116458871945 32.79077533709955, 46.553652114000045 32.79396247900007, "
                    "46.553652114000045 32.79677533709955, 46.55650605203508 32.79677533709955, "
                    "46.55650605203508 32.79077533709955, 46.55116458871945 32.79077533709955))")
    AKX = wkt.loads("MULTIPOLYGON (((46.55050605203508 32.79077533709955, 46.55050605203508 32.79677533709955, "
                    "46.55398191917566 32.79677533709955, 46.553030184894496 32.79077533709955, "
                    "46.55050605203508 32.79077533709955)), ((46.55350605203508 32.79377533709955, "
                    "46.553652114000045 32.79469615271703, 46.553652114000045 32.79396247900007, "
                    "46.55350605203508 32.79377533709955)))")

    def test_valid_shapes_geos_refuses_are_answered(self):
        a, b = self.AKL, self.AKX
        self.assertTrue(a.is_valid and b.is_valid)
        with self.assertRaises(shapely.errors.GEOSException):
            a.intersects(b)
        self.assertTrue(geom.holds(a, "intersects", b))
        self.assertAlmostEqual(geom.overlay(a, "intersection", b).area, a.intersection(b).area, places=9)
        # an STRtree predicate query prepares its query shape, and the prepared intersects does not raise (so needs no retry)
        self.assertEqual(shapely.STRtree([box(0, 0, 1, 1), b]).query(a, predicate="intersects").tolist(), [1])


class Dimension(unittest.TestCase):
    def test_areas_give_polygons_only(self):
        a, b, c = box(0, 0, 1, 1), box(1, 0, 2, 1), box(0.5, 0, 1.5, 1)
        self.assertEqual(a.intersection(b).geom_type, "LineString")
        self.assertTrue(geom.overlay(a, "intersection", b).is_empty)
        self.assertEqual(geom.overlay(a, "intersection", b).geom_type, "Polygon")
        got = geom.overlay(shapely.GeometryCollection([a, LineString([(5, 5), (6, 6)])]), "union", c)
        self.assertEqual(got.geom_type, "Polygon")
        self.assertAlmostEqual(got.area, 1.5, places=9)
        self.assertEqual(geom.clip(shapely.MultiPolygon([a, b]), 0, 0, 1, 1).geom_type, "Polygon")

    def test_lines_and_points_stay(self):
        x = geom.overlay(LineString([(0, 0), (2, 2)]), "intersection", LineString([(0, 2), (2, 0)]))
        self.assertEqual(x.geom_type, "Point")  # the crossings of two lines
        edge = geom.overlay(box(0, 0, 2, 2).boundary, "intersection", box(1, -1, 3, 3))
        self.assertAlmostEqual(edge.length, 4.0, places=9)
        self.assertEqual(geom.unite([LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)])]).length, 2.0)


class Edges(unittest.TestCase):
    def test_nested_collections_flatten(self):
        a, b = box(0, 0, 1, 1), box(2, 0, 3, 1)
        deep = shapely.GeometryCollection([shapely.GeometryCollection([a, shapely.MultiPolygon([b])])])
        self.assertEqual(len(geom.poly_parts(deep)), 2)
        self.assertAlmostEqual(geom.polygonal(deep).area, 2.0, places=9)

    def test_clip_refuses_an_inverted_box_and_gives_valid_polygons(self):
        with self.assertRaises(ValueError):
            geom.clip(box(0, 0, 1, 1), 1, 0, 0, 1)
        bow = wkt.loads("POLYGON ((0 0, 2 2, 2 0, 0 2, 0 0))")  # a bow tie: invalid, clip_by_rect keeps it so
        got = geom.clip(bow, -1, -1, 3, 3)
        self.assertTrue(got.is_valid)
        self.assertIn(got.geom_type, ("Polygon", "MultiPolygon"))


if __name__ == "__main__":
    unittest.main()
