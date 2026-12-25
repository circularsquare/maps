"""T-6307: the work-from-home share has one reader, and the pack step takes a pack to exactly its share.

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_work_from_home.py
"""
import json
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "tools", HERE.parent / "checks"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import packio  # noqa: E402
import testroot  # noqa: E402
import work_from_home as w  # noqa: E402

JOBS = np.array([1000.0, 3000.0, 500.0], "<f4")
POP = np.array([2000.0, 1000.0, 2500.0], "<f4")


class Share(unittest.TestCase):
    def test_a_local_figure_wins_and_the_table_is_capped(self):
        self.assertEqual(w.share({"iso2": "FR", "wfh": 0.2}), 0.2)
        self.assertEqual(w.share({"iso2": "US", "wfh": lambda: 0.249}), 0.249)  # a local figure over the cap stays
        self.assertEqual(w.share({"iso2": "GB"}), w.CAP)  # ONS 0.27, capped
        self.assertAlmostEqual(w.share({"iso2": "FR"}), (0.6 * 11.1 + 0.2 * 24.4) / 100)
        self.assertEqual(w.share({"iso2": "ZZ"}), 0.0)
        self.assertEqual(w.share({}), 0.0)

    def test_a_callable_is_read_once(self):
        calls = []
        cfg = {"wfh": lambda: calls.append(1) or 0.1}
        self.assertEqual((w.share(cfg), w.share(cfg)), (0.1, 0.1))
        self.assertEqual(len(calls), 1)

    def test_a_listed_country_places_farm_workers_by_rural_people_and_the_rest_evenly(self):
        import borders
        import h3
        import plan_config
        parent = h3.latlng_to_cell(11.5, 104.9, 8)
        kids = [h3.str_to_int(c) for c in h3.cell_to_children(parent, 9)]
        village = lambda: (kids, [300.0] * len(kids))  # noqa: E731  about 2,800 a km2 over the parent
        town = lambda: (kids[:1], [30000.0])  # noqa: E731
        base = (0.6 * 11.1 + 0.2 * 24.4) / 100
        cut = (5000.0, 1.0, 0.5)  # the village is under the country's cut, the town over it
        with mock.patch.object(borders, "load", return_value={"vulnerable_at_home": {"FR": 0.5}}), \
                mock.patch.object(plan_config, "vulnerable_share", return_value=0.52), \
                mock.patch.object(plan_config, "farm_share", return_value=0.32) as farm, \
                mock.patch.object(w, "rural_cut", return_value=cut):
            self.assertEqual(w.share({"iso2": "FR"}, village), round(base + 0.16 / 0.5 + 0.1, 3))
            self.assertEqual(w.share({"iso2": "FR"}, town), round(base + 0.1, 3))
            self.assertEqual(w.share({"iso2": "FR", "wfh": 0.2}), 0.2)
            self.assertEqual(w.share({"iso2": "ZZ"}), 0.0)
            with mock.patch.object(w, "rural_cut", return_value=(5000.0, 1.0, 0.2)):
                self.assertEqual(w.share({"iso2": "FR"}, village), w.MAX_SHARE)
            with mock.patch.object(w, "rural_cut", return_value=None):  # no rural figure: even
                self.assertEqual(w.share({"iso2": "FR"}, town), round(base + 0.26, 3))
            farm.return_value = 0.7  # more farm workers than vulnerable ones: all of the share is farm
            self.assertEqual(w.share({"iso2": "FR"}, village), round(base + 0.26 / 0.5, 3))
            self.assertEqual(w.share({"iso2": "FR"}, town), round(base, 3))
            farm.return_value = None  # no farm figure: even
            self.assertEqual(w.share({"iso2": "FR"}, village), round(base + 0.26, 3))
            self.assertRaises(ValueError, w.share, {"iso2": "FR"})
        parent_grid = w.grid([h3.str_to_int(parent)], [300.0 * len(kids)])
        self.assertTrue(all(np.allclose(a, b) for a, b in zip(w.grid(*village()), parent_grid)))

    def test_the_cut_holds_the_rural_share_exactly(self):
        people = np.array([10.0, 20.0, 30.0, 40.0, 40.0])
        density = np.array([100.0, 50.0, 300.0, 200.0, 200.0])  # two cells tie at the cut
        for share in (0.0, 0.1, 0.25, 0.5, 0.9, 1.0):
            d, part, _ = w.density_cut(people, density, share)
            rural = people[density < d].sum() + part * people[density == d].sum()
            self.assertAlmostEqual(rural, share * people.sum(), msg=share)

    def test_no_country_goes_over_the_cap(self):
        self.assertTrue(all(w.national(i) <= w.CAP for i in json.loads(Path(w.TABLE).read_text(encoding="utf-8"))))


class Step(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        (self.root / "data/packs").mkdir(parents=True)
        self.stem = str(self.root / "data/packs/zon")
        self.cfg = {"iso2": "FR"}
        self.b = SimpleNamespace(PACKS=str(self.root / "data/packs"), CITIES={"zon": self.cfg})
        patch = mock.patch.dict(sys.modules, {"build_city": self.b})
        patch.start()
        self.addCleanup(patch.stop)

    def make(self, old, work_rule=None):
        buf = bytearray()
        arrays = []
        for name, v in (("jobs", JOBS), ("commute_home", POP * np.float32(0.9)), ("commute_work", JOBS * np.float32(1 - old))):
            arrays.append({"name": name, "dtype": "f32", "per": "cell", "offset": len(buf), "count": len(v)})
            buf += np.asarray(v, "<f4").tobytes()
        header = {"arrays": arrays, "totals": {"jobs": 4500, "commute_home": 5000, "commute_work": int(round(4500 * (1 - old)))},
                  "commute": {"home": "x", "work": work_rule or w.PLAIN.format(old), "region_share": old}}
        packio.write(self.stem, header, bytes(buf))

    def read(self):
        header = json.loads(Path(self.stem + ".json").read_text(encoding="utf-8"))
        buf = Path(self.stem + ".bin").read_bytes()
        a = {x["name"]: np.frombuffer(buf, "<f4", x["count"], x["offset"]) for x in header["arrays"]}
        return header, a

    def test_merged_population_uses_only_its_own_trees_res9_copy(self):
        import built_dirs
        arrays = [{"name": "h3", "dtype": "u64", "offset": 0, "count": 1},
                  {"name": "pop", "dtype": "f32", "offset": 8, "count": 1}]
        header = {"arrays": arrays, "merged": {}}
        packio.write(self.stem, header, struct.pack("<Qf", 8, 200))
        np.testing.assert_array_equal(w.pack_cells(self.stem, header), [[8], [200]])
        res9 = built_dirs.res9(self.root)
        res9.mkdir(parents=True)
        packio.write(str(res9 / "zon"), {"arrays": arrays}, struct.pack("<Qf", 9, 100))
        np.testing.assert_array_equal(w.pack_cells(self.stem, header), [[9], [100]])

    def test_a_pack_goes_to_its_share_and_a_second_run_changes_nothing(self):
        self.make(0.0)
        before = self.read()[1]["commute_work"].sum()
        share = w.share(self.cfg)
        r = w.scale_pack("zon")
        header, a = self.read()
        self.assertEqual(r[0], 4500)
        self.assertAlmostEqual(a["commute_work"].sum(), JOBS.sum() * (1 - share), delta=0.5)
        self.assertAlmostEqual(a["commute_work"].sum() / before, 1 - share, places=5)
        self.assertEqual(header["commute"]["region_share"], share)
        self.assertEqual(header["commute"]["work"], w.PLAIN.format(share))
        self.assertAlmostEqual(header["totals"]["commute_work"], JOBS.sum() * (1 - share), delta=1)
        self.assertAlmostEqual(a["commute_home"].sum(), POP.sum() * 0.9 * (1 - share), delta=1)
        files = lambda: [Path(self.stem + e).read_bytes() for e in (".bin", ".json")]  # noqa: E731
        kept = files()
        self.assertIsNone(w.scale_pack("zon"))
        self.assertEqual(files(), kept)

    def test_a_real_joint_merged_pack_still_passes_read_pack(self):
        """The merge's own check runs read_pack on the scaled pack, gravity included."""
        import h3
        import pack_gate

        cell = h3.latlng_to_cell(47.2, -1.55, 8)
        lat, lon = h3.cell_to_latlng(cell)
        jobs, kept = 1000, 800
        external = jobs - kept
        before = {
            "format": 1, "cells": 1, "zones": 1, "arrays": [], "h3_res": 9, "origin": {"lat": lat, "lon": lon},
            "merged": {"cells_before": 7, "cells": 1, "parents": 1},
            "totals": {"pop": 2000, "jobs": jobs, "commute_home": jobs, "commute_work": jobs},
            "commute": {"work": w.PLAIN.format(0.0), "region_share": 0.0},
            "gravity": {"zone_m": 2000, "grid_origin_m": [-1000, -1000], "grid": [1, 1],
                        "decay": "exp", "decay_km": 1, "intrazonal_km": 1, "trips": kept, "mean_trip_km": 5,
                        "pull": {"band": [0.95, 1.05], "cap": 1.05, "held": 0, "fill": 1},
                        "joint": {"packs": ["zon", "other"], "commuters_out": external, "commuters_in": external}},
        }
        # One zone at one decay length keeps row * col / e trips within the pack.
        Path(self.stem + ".bin").touch()
        packio.put_arrays(self.stem, before, {
            "h3": ([h3.str_to_int(cell)], "u64", "cell"),
            "x_m": ([0], "f32", "cell"), "y_m": ([0], "f32", "cell"),
            **{name: ([value], "f32", "cell") for name, value in before["totals"].items()},
            "zone": ([0], "u32", "cell"), "zone_gx": ([0], "u32", "zone"), "zone_gy": ([0], "u32", "zone"),
            "zone_row": ([np.e * kept / jobs], "f64", "zone"), "zone_col": ([jobs], "f64", "zone"),
            "zone_home": ([kept], "f64", "zone"), "zone_work": ([kept], "f64", "zone"),
        })
        r = w.scale_pack("zon", self.stem)
        self.assertIsNotNone(r)
        self.assertLess(r[1], before["totals"]["commute_work"])
        with mock.patch.object(pack_gate, "PACKS", self.b.PACKS), mock.patch.object(pack_gate, "plan_row", return_value=None):
            figures, _ = pack_gate.joint_figures("zon", {})
        self.assertTrue(figures["read_pack"]["ok"], figures["read_pack"]["detail"])
        self.assertEqual(figures["mean_commute_km"], 1)
        self.assertIsNone(w.scale_pack("zon", self.stem))

    def test_a_local_figure_leaves_the_pack_alone(self):
        self.make(0.0)
        self.cfg["wfh"] = lambda: 0.1
        self.assertIsNone(w.scale_pack("zon"))

    def test_a_pack_over_its_share_goes_down_and_other_rules_are_left(self):
        self.make(0.27)  # England's metros: 0.27 to the cap's 0.20
        self.cfg["iso2"] = "GB"
        w.scale_pack("zon")
        self.assertAlmostEqual(self.read()[1]["commute_work"].sum(), JOBS.sum() * 0.8, delta=0.5)
        self.make(0.0, work_rule="tier 0 jobs x (1 - the census's at-home share)")
        self.assertIsNone(w.scale_pack("zon"))
        self.make(0.0)
        self.cfg["at_home"] = lambda lat, lon: 0
        self.assertIsNone(w.scale_pack("zon"))


if __name__ == "__main__":
    unittest.main()
