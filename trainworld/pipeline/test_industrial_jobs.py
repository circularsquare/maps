"""T-3376: OSM industrial land and the GHSL volume on it count at INDUSTRIAL_JOBS in the jobs proxy;
a cache from before the rule keeps its weights; the per-place cap reads the weights after the factor."""
import unittest

import h3
import numpy as np
import pandas as pd

import tier0

F = tier0.INDUSTRIAL_JOBS


def table(rows):
    return pd.DataFrame(rows, columns=["kind", "lat", "lon", "w", "ref", "name", "use", "m2"])


class Rule(unittest.TestCase):
    def test_place_weights(self):
        pl = table([("land", 0, 0, 10.0, "w1", "", "industrial", 5e4), ("land", 0, 0, 10.0, "w2", "", "commercial", 5e4),
                    ("job", 0, 0, 1.0, "", "", np.nan, 0.0)])
        self.assertEqual(tier0.place_weights(pl).tolist(), [10.0 * F, 10.0, 1.0])
        self.assertEqual(tier0.place_weights(pl.drop(columns=["use", "m2"])).tolist(), [10.0, 10.0, 1.0])

    def test_nres_k(self):
        c = h3.latlng_to_cell(1.26, 103.70, 9)
        cells = np.array([h3.str_to_int(x) for x in [c] + list(h3.grid_ring(c, 1))[:2]], np.uint64)
        index = {int(x): i for i, x in enumerate(cells)}
        area = [h3.cell_area(h3.int_to_str(int(x)), unit="m^2") for x in cells]
        pl = table([("land", 0, 0, 1.0, "a", "", "industrial", 2 * area[0]),       # more than the cell: at most 1
                    ("land", 0, 0, 1.0, "b", "", "industrial", 0.5 * area[1]),
                    ("land", 0, 0, 1.0, "c", "", "commercial", area[2])])
        k = tier0.industrial_nres_k(cells, cells.copy(), index, pl)
        np.testing.assert_allclose(k, [F, 1 - (1 - F) * 0.5, 1.0])
        sig = {"nres_v": np.full(3, 100.0), "nres_s": np.full(3, 10.0)}
        base = tier0.nres_signal(sig)
        np.testing.assert_allclose(tier0.nres_signal({**sig, "nres_k": k}), base * k)

    def test_cap_after_factor(self):
        # one industrial area of 100 against 900 elsewhere: the cap is set on the total after the factor
        pl = table([("land", 0, 0, 100.0, "big", "", "industrial", 1e6)] + [("job", 0, i * 1e-3, 1.0, "", "", "", 0.0) for i in range(900)])
        w = tier0.place_weights(pl)
        capped, w0, cap_w = tier0.cap_places(pl, w, np.ones(len(pl), bool), 0.5)
        self.assertAlmostEqual(w0, 900 + 100 * F)
        self.assertAlmostEqual(cap_w, tier0.PLACE_JOBS_CAP / 0.5 * w0)
        self.assertAlmostEqual(capped[0], min(100 * F, cap_w))


if __name__ == "__main__":
    unittest.main()
