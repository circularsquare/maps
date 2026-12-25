"""T-7689, docs/world-run.md "A planned city": published district shares survive airport staffing."""
from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import numpy as np
import shapely

import district_jobs as dj
import enrich_airports as air
from geom import overlay, unite
import tier0


class DistrictJobs(unittest.TestCase):
    def test_published_shares(self):
        for city, iso, size in (("hon", "HK", 18), ("sin", "SG", 45)):
            with self.subTest(city=city):
                counts, publisher, url = dj.table(iso)
                shapes = dict(dj.units(iso, counts))
                self.assertEqual(len(counts), size)
                self.assertEqual(shapes.keys(), counts.keys())
                hooks = dj.plan_hooks({"iso2": iso})
                self.assertEqual(set(hooks), {"jobs", "jobs_url"})
                self.assertEqual(hooks["jobs_url"], url)
                points = [g.representative_point() for g in shapes.values()]
                airports = []
                if iso == "HK":
                    airport = shapely.Point(113.914862, 22.31184)
                    self.assertTrue(shapes["Islands"].contains(airport))
                    points.append(overlay(shapes["Islands"], "difference", airport.buffer(0.06)).representative_point())
                    points.append(airport)
                    airports.append(dict(ident="VHHH", iata="HKG", lat=airport.y, lon=airport.x))
                n = len(points)
                sig = dict(h3=np.arange(n), lat=shapely.get_y(points), lon=shapely.get_x(points),
                           pop=np.full(n, 7_000_000 / n))
                weight = np.ones(n)
                weight[-1] = 0.01
                weight /= weight.sum()
                with (patch.object(tier0, "worldbank", return_value=(0.5, 0.2, 2024)),
                      patch.object(air, "airports_in", return_value=airports),
                      patch.object(air, "best_boardings", return_value=(1e6, 2024, "test")),
                      redirect_stdout(io.StringIO())):
                    out, source = hooks["jobs"](city, unite(list(shapes.values())), sig, weight)
                self.assertTrue(source.startswith(publisher))
                self.assertFalse(source.startswith("tier 0 proxy"))
                self.assertAlmostEqual(out.sum(), 3_500_000)
                for name, polygon in shapes.items():
                    here = shapely.contains_xy(polygon, sig["lon"], sig["lat"])
                    self.assertAlmostEqual(out[here].sum() / out.sum(), counts[name] / sum(counts.values()), msg=name)
                if airports:
                    near = air.metres(airport.y, airport.x, sig["lat"], sig["lon"]) <= air.STAFF_RADIUS_M
                    islands = shapely.contains_xy(shapes["Islands"], sig["lon"], sig["lat"])
                    plain = out[islands].sum() * weight[near & islands].sum() / weight[islands].sum()
                    self.assertLess(plain, 60_000)
                    self.assertAlmostEqual(out[near].sum(), 60_000)


if __name__ == "__main__":
    unittest.main()
