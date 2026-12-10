"""T-5998: a zone's normalisers split by country add up to the normalisers, each part at its country's index and
the cells with no country in a bin of their own, and the parts file has the shape trip_bands' `CountryParts` reads."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import country_parts as CP  # noqa: E402
import market_zones as MZ  # noqa: E402
import world_field as W  # noqa: E402


def tiny_field():
    """A field of five r3 cells, all beyond W.MID_KM of (0, 0) (so only the far branch), in countries 0 and 1
    and one with no country (-1, as the world field marks it), with the pull off in both."""
    lon, lat, country = np.array([20.0, 30.0, 40.0, -25.0, -40.0]), np.array([0.0, 5.0, -5.0, 10.0, -8.0]), np.array([0, 1, 0, 1, -1])
    assert (W.km(0.0, 0.0, lon, lat) > W.MID_KM).all()
    empty = SimpleNamespace(lon=np.zeros(0), lat=np.zeros(0), country=np.zeros(0, np.int64), start=np.zeros(0, np.int64), end=np.zeros(0, np.int64))
    F = object.__new__(MZ.Field)
    F.wf = SimpleNamespace(r5=empty, r4=empty, r3=SimpleNamespace(lon=lon, lat=lat, country=country),
                           countries=[{"iso2": "AA"}, {"iso2": "BB"}])
    none = np.zeros(0)
    F.a = [none, none, np.array([4e5, 2e5, 1e6, 3e5, 6e5])]
    F.tb = [none, none, np.array([2e5, 7e5, 5e5, 1e5, 4e5])]
    F.inc = [none, none, np.array([0.4, 1.0, 0.7, 0.2, 0.5])]
    F.floor = np.array([[1.0, 0.3], [0.3, 1.0]])
    F.off = np.array([True, True])
    return F


class Normalisers(unittest.TestCase):
    def test_parts_add_up_to_the_normalisers(self):
        F = tiny_field()
        ng, nt, gp, tp = F.normalisers(0.0, 0.0, 0, 0.5, by_country=True)
        self.assertEqual((ng, nt), F.normalisers(0.0, 0.0, 0, 0.5))
        # the two countries, then the no-country cells' own bin: none of the sums is dropped
        self.assertEqual((len(gp), len(tp)), (3, 3))
        self.assertTrue(ng > 0 and nt > 0 and (gp > 0).all() and (tp > 0).all())
        self.assertAlmostEqual(gp.sum() / ng, 1, delta=1e-12)
        self.assertAlmostEqual(tp.sum() / nt, 1, delta=1e-12)
        # each bin's part is the normaliser of a field holding only that bin's cells
        for code, at in ((0, 0), (-1, 2)):
            only = tiny_field()
            keep = only.wf.r3.country == code
            only.wf.r3 = SimpleNamespace(lon=only.wf.r3.lon[keep], lat=only.wf.r3.lat[keep], country=only.wf.r3.country[keep])
            only.a, only.tb, only.inc = ([x[0], x[1], x[2][keep]] for x in (only.a, only.tb, only.inc))
            ng_c, nt_c = only.normalisers(0.0, 0.0, 0, 0.5)
            self.assertAlmostEqual(gp[at] / ng_c, 1, delta=1e-12)
            self.assertAlmostEqual(tp[at] / nt_c, 1, delta=1e-12)


class File(unittest.TestCase):
    def test_shape_is_what_trip_bands_reads(self):
        doc = CP.parts_doc("tyo", ["AA", "BB", "CC"], [np.array([12345.6789, 0.0, 3.0, 0.5])], [np.array([0.0, 2.0e-9, 0.0, 0.0])])
        doc = json.loads(json.dumps(doc))
        self.assertEqual(sorted(doc), ["countries", "ng", "nt", "zone"])
        self.assertEqual(doc["zone"], "tyo")
        self.assertEqual(doc["countries"], ["AA", "BB", "CC"])
        self.assertEqual(doc["ng"], [[[0, 12345.68], [2, 3.0], [-1, 0.5]]])
        self.assertEqual(doc["nt"], [[[1, 2e-9]]])
        for k, v in doc["ng"][0] + doc["nt"][0]:
            self.assertIsInstance(k, int)
            self.assertIsInstance(v, float)


if __name__ == "__main__":
    unittest.main()
