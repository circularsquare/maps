"""T-5998: a zone's normalisers split by country add up to the normalisers, each part at its country's index,
and the parts file has the shape trip_bands' `CountryParts` reads."""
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
    """A field of four r3 cells, all beyond W.MID_KM of (0, 0) (so only the far branch), in countries 0 and 1,
    with the pull off in both."""
    lon, lat, country = np.array([20.0, 30.0, 40.0, -25.0]), np.array([0.0, 5.0, -5.0, 10.0]), np.array([0, 1, 0, 1])
    assert (W.km(0.0, 0.0, lon, lat) > W.MID_KM).all()
    empty = SimpleNamespace(lon=np.zeros(0), lat=np.zeros(0), country=np.zeros(0, np.int64), start=np.zeros(0, np.int64), end=np.zeros(0, np.int64))
    F = object.__new__(MZ.Field)
    F.wf = SimpleNamespace(r5=empty, r4=empty, r3=SimpleNamespace(lon=lon, lat=lat, country=country),
                           countries=[{"iso2": "AA"}, {"iso2": "BB"}])
    none = np.zeros(0)
    F.a = [none, none, np.array([4e5, 2e5, 1e6, 3e5])]
    F.tb = [none, none, np.array([2e5, 7e5, 5e5, 1e5])]
    F.inc = [none, none, np.array([0.4, 1.0, 0.7, 0.2])]
    F.floor = np.array([[1.0, 0.3], [0.3, 1.0]])
    F.off = np.array([True, True])
    return F


class Normalisers(unittest.TestCase):
    def test_parts_add_up_to_the_normalisers(self):
        F = tiny_field()
        ng, nt, gp, tp = F.normalisers(0.0, 0.0, 0, 0.5, by_country=True)
        self.assertEqual((ng, nt), F.normalisers(0.0, 0.0, 0, 0.5))
        self.assertEqual((len(gp), len(tp)), (2, 2))
        self.assertTrue(ng > 0 and nt > 0 and (gp > 0).all() and (tp > 0).all())
        self.assertAlmostEqual(gp.sum() / ng, 1, delta=1e-12)
        self.assertAlmostEqual(tp.sum() / nt, 1, delta=1e-12)
        # country 0's part is the normaliser of a field holding only country 0's cells
        only0 = tiny_field()
        keep = only0.wf.r3.country == 0
        only0.wf.r3 = SimpleNamespace(lon=only0.wf.r3.lon[keep], lat=only0.wf.r3.lat[keep], country=only0.wf.r3.country[keep])
        only0.a, only0.tb, only0.inc = ([x[0], x[1], x[2][keep]] for x in (only0.a, only0.tb, only0.inc))
        ng0, nt0 = only0.normalisers(0.0, 0.0, 0, 0.5)
        self.assertAlmostEqual(gp[0] / ng0, 1, delta=1e-12)
        self.assertAlmostEqual(tp[0] / nt0, 1, delta=1e-12)


class File(unittest.TestCase):
    def test_shape_is_what_trip_bands_reads(self):
        doc = CP.parts_doc("tyo", ["AA", "BB", "CC"], [np.array([12345.6789, 0.0, 3.0])], [np.array([0.0, 2.0e-9, 0.0])])
        doc = json.loads(json.dumps(doc))
        self.assertEqual(sorted(doc), ["countries", "ng", "nt", "zone"])
        self.assertEqual(doc["zone"], "tyo")
        self.assertEqual(doc["countries"], ["AA", "BB", "CC"])
        self.assertEqual(doc["ng"], [[[0, 12345.68], [2, 3.0]]])
        self.assertEqual(doc["nt"], [[[1, 2e-9]]])
        for k, v in doc["ng"][0] + doc["nt"][0]:
            self.assertIsInstance(k, int)
            self.assertIsInstance(v, float)


if __name__ == "__main__":
    unittest.main()
