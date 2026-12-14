"""Seam record tolerance/taper checks, seams.py multi-region pairs, US exclusion, river-gap closing, and 5-10 km ramp."""
import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))

import seam_record  # noqa: E402
import seams  # noqa: E402


def _write_pack(packs_dir, pid, loaded, seamless_map, country=None, taper_km=None):
    joint = {"packs": list(loaded), "seamless": seamless_map}
    if taper_km is not None:
        joint["taper_km"] = taper_km
    header = {"gravity": {"joint": joint}}
    if country is not None:
        header["country"] = country
    (packs_dir / f"{pid}.json").write_text(json.dumps(header), encoding="utf-8")


class SeamRecordTolerance(unittest.TestCase):
    def test_f32_roundtrip_drift_is_not_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packs = root / "packs"
            packs.mkdir()
            borders = root / "borders.json"
            borders.write_text(
                json.dumps({
                    "seamless": [
                        {"a": "feg", "b": "tag", "factor": 0.943},
                        {"a": "nne", "b": "sgs", "factor": 0.983},
                    ],
                }),
                encoding="utf-8",
            )
            # f32 round-trip values previously written by joint_gravity
            _write_pack(packs, "feg", ["feg", "tag"], {"tag": 0.9430000185966492})
            _write_pack(packs, "tag", ["feg", "tag"], {"feg": 0.9430000185966492})
            _write_pack(packs, "nne", ["nne", "sgs"], {"sgs": 0.9829999804496765})
            _write_pack(packs, "sgs", ["nne", "sgs"], {"nne": 0.9829999804496765})

            res = seam_record.check(packs, borders)
            self.assertEqual(res["stale"], {})

    def test_genuine_drift_still_flags_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packs = root / "packs"
            packs.mkdir()
            borders = root / "borders.json"
            borders.write_text(
                json.dumps({"seamless": [{"a": "feg", "b": "tag", "factor": 0.943}]}),
                encoding="utf-8",
            )
            _write_pack(packs, "feg", ["feg", "tag"], {"tag": 0.944})
            _write_pack(packs, "tag", ["feg", "tag"], {"feg": 0.94301})

            res = seam_record.check(packs, borders)
            self.assertEqual(seam_record.stale_ids(res), ["feg", "tag"])

    def test_taper_km_drift_flags_non_us_and_skips_us(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packs = root / "packs"
            packs.mkdir()
            borders = root / "borders.json"
            borders.write_text(
                json.dumps({"domestic_taper_km": 8.0, "domestic_taper_off": ["US"], "seamless": []}),
                encoding="utf-8",
            )
            _write_pack(packs, "dor", ["dor", "ess"], {}, country="DE")
            _write_pack(packs, "ess", ["dor", "ess"], {}, country="DE", taper_km=8.0)
            _write_pack(packs, "nyc", ["nyc", "phl"], {}, country="US", taper_km=0.0)

            res = seam_record.check(packs, borders)
            self.assertEqual(seam_record.stale_ids(res), ["dor"])
            self.assertIn("taper_km solved at 0, now 8", seam_record.lines(res)[0])


class SeamsMultiRegion(unittest.TestCase):
    BORDERS = {"admin1_default": {"US": 0.23, "JP": 0.5}, "pack_line_default": 0.5}

    def test_tier0_single_region_keeps_pack_id_keys(self):
        meta = [
            {"id": "fos", "country": "CN", "regions": ["00"]},
            {"id": "gua", "country": "CN", "regions": ["00"]},
        ]
        seam_map = {(0, 1): {"km": 20, "side": 300_000.0}}
        got = seams.pairs_from_seams(seam_map, meta, self.BORDERS)
        self.assertEqual(got, [{"a": "fos", "b": "gua", "factor": 1.0, "km": 20, "side": 300_000}])

    def test_multi_region_packs_skip_shared_regions_and_do_not_crash(self):
        # Two multi-region JP packs sharing region "26"; unshared regions pair cleanly without raising AssertionError
        meta = [
            {"id": "osa", "country": "JP", "regions": ["26", "27", "28"]},
            {"id": "kyx", "country": "JP", "regions": ["25", "26", "29"]},
        ]
        seam_map = {(0, 1): {"km": 15, "side": 250_000.0}}
        got = seams.pairs_from_seams(seam_map, meta, self.BORDERS)
        keys = [(p["a"], p["b"]) for p in got]
        self.assertEqual(
            keys,
            [
                ("JP:25", "JP:27"),
                ("JP:25", "JP:28"),
                ("JP:27", "JP:29"),
                ("JP:28", "JP:29"),
            ],
        )
        self.assertTrue(all(p["factor"] == 1.0 for p in got))

    def test_us_pairs_are_excluded(self):
        meta = [
            {"id": "nyc", "country": "US", "regions": ["09", "34", "36"]},
            {"id": "phl", "country": "US", "regions": ["10", "34", "42"]},
        ]
        seam_map = {(0, 1): {"km": 20, "side": 300_000.0}}
        self.assertEqual(seams.pairs_from_seams(seam_map, meta, self.BORDERS), [])
        # Even when domestic_taper_off lists another country without US, US stays excluded
        custom = {**self.BORDERS, "domestic_taper_off": ["CA"]}
        self.assertEqual(seams.pairs_from_seams(seam_map, meta, custom), [])
        ca_meta = [
            {"id": "tor", "country": "CA", "regions": ["00"]},
            {"id": "ham", "country": "CA", "regions": ["00"]},
        ]
        self.assertEqual(seams.pairs_from_seams(seam_map, ca_meta, custom), [])

    def test_mixed_multi_region_and_tier0_pack(self):
        meta = [
            {"id": "osa", "country": "JP", "regions": ["26", "27"]},
            {"id": "shg", "country": "JP", "regions": ["00"]},
        ]
        seam_map = {(0, 1): {"km": 12, "side": 125_000.0}}
        got = seams.pairs_from_seams(seam_map, meta, self.BORDERS)
        keys = [(p["a"], p["b"]) for p in got]
        self.assertEqual(keys, [("JP:26", "shg"), ("JP:27", "shg")])
        # km >= 10 gives t_km = 1.0, t_side = (125k - 50k) / 150k = 0.5 -> 0.5 + 0.5 * 0.5 = 0.75
        self.assertTrue(all(p["factor"] == 0.75 for p in got))

    def test_all_shared_regions_emits_nothing(self):
        meta = [
            {"id": "a", "country": "JP", "regions": ["27"]},
            {"id": "b", "country": "JP", "regions": ["27"]},
        ]
        seam_map = {(0, 1): {"km": 20, "side": 300_000.0}}
        self.assertEqual(seams.pairs_from_seams(seam_map, meta, self.BORDERS), [])


class SeamsRiverGap(unittest.TestCase):
    def _build_grid(self, cells, W):
        """cells: list of (row, col, pop, pack_idx) -> sorted (key, ppl, pk) arrays."""
        rows = sorted((r * W + c, float(p), int(k)) for r, c, p, k in cells)
        key = np.array([x[0] for x in rows], dtype=np.int64)
        ppl = np.array([x[1] for x in rows], dtype=np.float64)
        pk = np.array([x[2] for x in rows], dtype=np.int32)
        return key, ppl, pk

    def test_one_pixel_horizontal_river_gap_is_closed(self):
        # Pack 0 at col 2, 1-pixel river gap at col 3, Pack 1 at col 4, over 10 rows
        W = 20
        cells = []
        for r in range(10):
            cells.append((r, 2, 10_000.0, 0))
            cells.append((r, 4, 10_000.0, 1))
        key, ppl, pk = self._build_grid(cells, W)
        got = seams.seams(key, ppl, pk, W)
        self.assertIn((0, 1), got)
        self.assertEqual(got[(0, 1)]["km"], 10)
        self.assertEqual(got[(0, 1)]["side"], 100_000.0)

    def test_one_pixel_vertical_river_gap_is_closed(self):
        # Pack 0 at row 2, 1-pixel river gap at row 3, Pack 1 at row 4, over 8 cols
        W = 20
        cells = []
        for c in range(8):
            cells.append((2, c, 12_000.0, 0))
            cells.append((4, c, 12_000.0, 1))
        key, ppl, pk = self._build_grid(cells, W)
        got = seams.seams(key, ppl, pk, W)
        self.assertIn((0, 1), got)
        self.assertEqual(got[(0, 1)]["km"], 8)
        self.assertEqual(got[(0, 1)]["side"], 96_000.0)

    def test_two_pixel_gap_is_not_closed(self):
        # Pack 0 at col 2, 2-pixel gap at cols 3-4, Pack 1 at col 5
        W = 20
        cells = []
        for r in range(10):
            cells.append((r, 2, 10_000.0, 0))
            cells.append((r, 5, 10_000.0, 1))
        key, ppl, pk = self._build_grid(cells, W)
        self.assertEqual(dict(seams.seams(key, ppl, pk, W)), {})

    def test_contiguous_border_is_not_double_counted(self):
        # Pack 0 at col 2, Pack 1 at cols 3 and 4 (no gap): border km must stay 10, not 20
        W = 20
        cells = []
        for r in range(10):
            cells.append((r, 2, 10_000.0, 0))
            cells.append((r, 3, 5_000.0, 1))
            cells.append((r, 4, 5_000.0, 1))
        key, ppl, pk = self._build_grid(cells, W)
        got = seams.seams(key, ppl, pk, W)
        self.assertEqual(got[(0, 1)]["km"], 10)

    def test_row_wrap_does_not_bridge_across_grid_edge(self):
        # col W-2 and next row col 0 have key difference 2, must not bridge
        W = 10
        cells = []
        for r in range(8):
            cells.append((r, W - 2, 10_000.0, 0))
            cells.append((r + 1, 0, 10_000.0, 1))
        key, ppl, pk = self._build_grid(cells, W)
        self.assertEqual(dict(seams.seams(key, ppl, pk, W)), {})


class SeamsKmRamp(unittest.TestCase):
    BORDERS = {"admin1_default": {"DE": 0.5}, "pack_line_default": 0.5}
    META = [
        {"id": "dor", "country": "DE", "regions": ["00"]},
        {"id": "ess", "country": "DE", "regions": ["00"]},
    ]

    def test_at_or_below_5km_gives_no_lift(self):
        for km in (0, 4, 5):
            got = seams.pairs_from_seams({(0, 1): {"km": km, "side": 300_000.0}}, self.META, self.BORDERS)
            self.assertEqual(got, [], f"km={km} should produce no lift")

    def test_listed_country_keeps_full_factor_at_midpoint(self):
        data = dict(self.BORDERS, commute_reach_km={"DE": 12})
        got = seams.pairs_from_seams({(0, 1): {"km": 7.5, "side": 300_000.0}}, self.META, data)
        self.assertEqual(got[0]["factor"], 1.0)

    def test_midpoint_7_5km_gives_half_lift(self):
        got = seams.pairs_from_seams({(0, 1): {"km": 7.5, "side": 300_000.0}}, self.META, self.BORDERS)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["factor"], 0.75)

    def test_at_or_above_10km_keeps_full_lift(self):
        for km in (10, 11, 14, 15, 25):
            got = seams.pairs_from_seams({(0, 1): {"km": km, "side": 300_000.0}}, self.META, self.BORDERS)
            self.assertEqual(len(got), 1)
            self.assertEqual(got[0]["factor"], 1.0, f"km={km} should reach full lift")

    def test_combined_km_and_side_midpoint(self):
        # t_km = 0.5 at 7.5 km, t_side = 0.5 at 125k -> t = 0.25 -> 0.5 + 0.25 * 0.5 = 0.625
        got = seams.pairs_from_seams({(0, 1): {"km": 7.5, "side": 125_000.0}}, self.META, self.BORDERS)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["factor"], 0.625)


class Grid:
    X0, Y0, PIX, W = 0, 8, 1, 100
    version = 1

    def __init__(self):
        self.calls = []

    def people_stamp(self):
        return self.version

    def pixels(self, bounds):
        self.calls.append(bounds)
        x, y = np.meshgrid(np.arange(4) + 0.5, np.arange(8) + 0.5)
        return x.ravel(), y.ravel(), np.full(x.size, 10000, np.float32)


class SeamPixels(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.cache = root / "pixels.pkl"
        self.borders = root / "borders.json"
        self.borders.write_text('{"pack_line_default":0.5}')
        stack.enter_context(mock.patch.multiple(seams, PIXELS=self.cache, BORDERS=self.borders))
        stack.enter_context(mock.patch.multiple(seams.wp, PACKS=root, to_moll=lambda g: g))
        self.reg = [{"id": z} for z in "abc"]
        for i, z in enumerate("abc"):
            (root / f"{z}.json").write_text('{"country":"CA","regions":{"ids":["00"]}}')
            self.box(z, i, i + 1)
        self.pop = Grid()

    def box(self, zone, left, right):
        path = seams.wp.PACKS / f"{zone}.boundary.geojson"
        path.write_text(shapely.to_geojson(shapely.box(left, 0, right, 8)))

    def pairs(self, calls, dry=False):
        self.pop.calls.clear()
        pairs, _ = seams.find_pairs(self.reg, self.pop, dry)
        self.assertEqual(len(self.pop.calls), calls)
        return pairs

    def test_boundary_order_and_membership(self):
        first = self.pairs(3)
        self.assertEqual(len(first), 2)
        self.assertEqual(self.pairs(0), first)
        self.box("c", 2, 4)
        self.pairs(1)
        self.assertEqual(self.pop.calls, [(2, 0, 4, 8)])
        self.box("c", 2, 3)
        self.assertEqual(self.pairs(1), first)
        a = self.reg.pop(0)
        self.assertEqual(len(self.pairs(0)), 1)
        self.reg.insert(0, a)
        self.assertEqual(self.pairs(1), first)
        self.box("a", 0, 2)
        self.assertEqual(self.pairs(1)[0]["b"], "c")
        self.reg.reverse()
        self.assertEqual(self.pairs(0), first)

    def test_rules_and_headers_are_live(self):
        first = self.pairs(3)
        self.borders.write_text('{"commute_reach_km":{"CA":20}}')
        self.assertNotEqual(self.pairs(0)[0]["factor"], first[0]["factor"])
        (seams.wp.PACKS / "a.json").write_text('{"country":"US"}')
        self.assertEqual(len(self.pairs(0)), 1)
        self.borders.write_text('{"domestic_taper_off":["CA"]}')
        self.assertEqual(self.pairs(0), [])

    def test_population_dry_and_broken_cache(self):
        first = self.pairs(3)
        before = self.cache.read_bytes()
        self.pop.version += 1
        self.assertEqual(self.pairs(3, dry=True), first)
        self.assertEqual(self.cache.read_bytes(), before)
        self.assertEqual(self.pairs(3), first)
        self.cache.write_bytes(b"broken")
        self.assertEqual(self.pairs(3), first)

    def test_wrong_shape_recomputes_pixels(self):
        first = self.pairs(3)
        stamp = seams.kept.undump(self.cache)["stamp"]
        for bad in (["old"], {"zones": {}}, {"stamp": stamp}, {"stamp": stamp, "zones": []}):
            with self.subTest(cache=bad):
                seams.kept.dump(self.cache, bad)
                self.assertEqual(self.pairs(3), first)

    def test_people_stamp(self):
        import admin_totals
        import plan_sources as ps
        pop = ps.Pop.__new__(ps.Pop)
        pop.census = True
        pop.tif = self.borders
        totals = self.borders.with_name("totals.csv")
        totals.write_text("1")
        cfg = {"totals": totals, "polygons": self.borders, "parent": "a"}
        replacements = {"ABC": self.borders}
        with mock.patch.multiple(ps, NE=self.borders, NE_REPLACE=replacements, census_isos=lambda: {"CAN": "CA"}), \
                mock.patch.multiple(admin_totals, CONFIGS={"CA": cfg}, source_path=lambda p: p):
            first = pop.people_stamp()
            cfg["jobs"] = "other"
            self.assertEqual(pop.people_stamp(), first)
            cfg["parent"] = "b"
            self.assertNotEqual(pop.people_stamp(), first)
            cfg["parent"] = "a"
            replacements["DEF"] = replacements.pop("ABC")
            self.assertNotEqual(pop.people_stamp(), first)
            replacements["ABC"] = replacements.pop("DEF")
            totals.write_text("123")
            self.assertNotEqual(pop.people_stamp(), first)
            pop.census = False
            raw = pop.people_stamp()
            self.assertNotEqual(raw, first)
            totals.unlink()
            self.assertEqual(pop.people_stamp(), raw)


if __name__ == "__main__":
    unittest.main()
