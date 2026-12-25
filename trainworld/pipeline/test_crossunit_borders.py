"""Unit tests for cross-unit commute conservation, stale solve unit detection, unified border
tables (borders.py, borders.json, longhaul.json, tier0.border), and Natural Earth touching."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import border_table  # noqa: E402
import borders  # noqa: E402
import build_city  # noqa: E402
import market_zones  # noqa: E402
import pair_files  # noqa: E402
import tier0  # noqa: E402


def _write_joint(work, name, solved, packs, rows, solved_at):
    idx = {p: i for i, p in enumerate(packs)}
    doc = {
        "packs": list(packs),
        "solved": list(solved),
        "solved_at": float(solved_at),
        "source": f"test:{name}",
        "home_pack": [idx[h] for h, _hz, _w, _wz, _t in rows],
        "home_zone": [list(hz) for _h, hz, _w, _wz, _t in rows],
        "work_pack": [idx[w] for _h, _hz, w, _wz, _t in rows],
        "work_zone": [list(wz) for _h, _hz, _w, wz, _t in rows],
        "trips": [float(t) for _h, _hz, _w, _wz, t in rows],
    }
    p = Path(work) / f"{name}.joint_commutes.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


class CrossUnitRescaleTests(unittest.TestCase):
    def _reg(self, ids):
        return {"cities": [{"id": i, "place": k} for k, i in enumerate(ids)]}

    def test_moselle_luxembourg_rescale_conserves_residents(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            # Older lum-lu solve: lum sends 2,768 to mol and 1,000 to bef (K_lum = 3,768)
            _write_joint(
                work,
                "lum-lu",
                solved=["lum"],
                packs=["lum", "mol", "bef"],
                rows=[
                    ("lum", (0, 0), "mol", (1, 0), 1768.0),
                    ("lum", (0, 1), "mol", (1, 1), 1000.0),
                    ("lum", (0, 0), "bef", (2, 0), 1000.0),
                    ("mol", (1, 0), "lum", (0, 0), 884.0),
                ],
                solved_at=100.0,
            )
            # Newer par-fr solve: overwrites (lum, mol) with 4,555 and (mol, lum) with 523
            _write_joint(
                work,
                "par-fr",
                solved=["mol", "par"],
                packs=["mol", "par", "lum"],
                rows=[
                    ("lum", (0, 0), "mol", (1, 0), 2555.0),
                    ("lum", (0, 1), "mol", (1, 1), 2000.0),
                    ("mol", (1, 0), "lum", (0, 0), 523.0),
                    ("mol", (1, 0), "par", (3, 0), 5000.0),
                ],
                solved_at=200.0,
            )
            reg = self._reg(["lum", "mol", "bef", "par"])
            g = market_zones.Groups(reg, pairs=work)

            lum_mol = [r for r in g.rows["lum"] if r[1] == "mol"]
            lum_bef = [r for r in g.rows["lum"] if r[1] == "bef"]
            mol_lum = [r for r in g.rows["mol"] if r[1] == "lum"]

            self.assertAlmostEqual(sum(r[3] for r in lum_mol), 2768.0, places=9)
            self.assertAlmostEqual(sum(r[3] for r in lum_bef), 1000.0, places=9)
            self.assertAlmostEqual(sum(r[3] for r in g.rows["lum"]), 3768.0, places=9)
            # Square shares from the newer par-fr file are preserved
            self.assertAlmostEqual(lum_mol[0][3] / sum(r[3] for r in lum_mol), 2555.0 / 4555.0, places=9)
            # mol's own-solve row to lum is untouched
            self.assertAlmostEqual(sum(r[3] for r in mol_lum), 523.0, places=9)
            self.assertAlmostEqual(g.rescaled["lum"], 2768.0 / 4555.0, places=9)
            self.assertEqual(g.stale, {})

            # Same result when restricted with `only=["lum"]`
            g_only = market_zones.Groups(reg, only=["lum"], pairs=work)
            self.assertAlmostEqual(sum(r[3] for r in g_only.rows["lum"]), 3768.0, places=9)
            self.assertAlmostEqual(g_only.rescaled["lum"], 2768.0 / 4555.0, places=9)

    def test_unchanged_neighbour_solve_gives_zero_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            _write_joint(
                work,
                "lum-lu",
                solved=["lum"],
                packs=["lum", "mol", "bef"],
                rows=[
                    ("lum", (0, 0), "mol", (1, 0), 2768.0),
                    ("lum", (0, 0), "bef", (2, 0), 1000.0),
                ],
                solved_at=100.0,
            )
            _write_joint(
                work,
                "par-fr",
                solved=["mol"],
                packs=["mol", "lum"],
                rows=[("lum", (0, 0), "mol", (1, 0), 2768.0)],
                solved_at=200.0,
            )
            g = market_zones.Groups(self._reg(["lum", "mol", "bef"]), pairs=work)
            self.assertAlmostEqual(sum(r[3] for r in g.rows["lum"]), 3768.0, places=9)
            self.assertEqual(g.rescaled, {})
            self.assertEqual(g.stale, {})

    def test_within_pack_pairs_excluded_from_rescale(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            _write_joint(
                work,
                "lum-lu",
                solved=["lum"],
                packs=["lum", "mol"],
                rows=[
                    ("lum", (0, 0), "lum", (0, 1), 900.0),
                    ("lum", (0, 0), "mol", (1, 0), 2000.0),
                ],
                solved_at=100.0,
            )
            _write_joint(
                work,
                "par-fr",
                solved=["mol"],
                packs=["mol", "lum"],
                rows=[("lum", (0, 0), "mol", (1, 0), 2500.0)],
                solved_at=200.0,
            )
            g = market_zones.Groups(self._reg(["lum", "mol"]), pairs=work)
            cross = [r for r in g.rows["lum"] if r[1] != "lum"]
            self.assertAlmostEqual(sum(r[3] for r in cross), 2000.0, places=9)
            self.assertAlmostEqual(g.rescaled["lum"], 2000.0 / 2500.0, places=9)

    def test_guard_outside_bounds_skips_rescale_and_marks_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            _write_joint(
                work,
                "lum-lu",
                solved=["lum"],
                packs=["lum", "mol"],
                rows=[("lum", (0, 0), "mol", (1, 0), 2000.0)],
                solved_at=100.0,
            )
            _write_joint(
                work,
                "par-fr",
                solved=["mol"],
                packs=["mol", "lum"],
                rows=[("lum", (0, 0), "mol", (1, 0), 10000.0)],
                solved_at=200.0,
            )
            g = market_zones.Groups(self._reg(["lum", "mol"]), pairs=work)
            self.assertAlmostEqual(sum(r[3] for r in g.rows["lum"]), 10000.0, places=9)
            self.assertEqual(g.rescaled, {})
            self.assertIn("lum", g.stale)
            self.assertAlmostEqual(g.stale["lum"], 0.2, places=9)

    def test_parked_work_pack_not_redistributed_onto_neighbours(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            # Older lum-lu solve sends 2,000 to mol, 1,000 to bef, and 1,000 to prk (which later parked)
            _write_joint(
                work,
                "lum-lu",
                solved=["lum"],
                packs=["lum", "mol", "bef", "prk"],
                rows=[
                    ("lum", (0, 0), "mol", (1, 0), 2000.0),
                    ("lum", (0, 0), "bef", (2, 0), 1000.0),
                    ("lum", (0, 0), "prk", (3, 0), 1000.0),
                ],
                solved_at=100.0,
            )
            # Newer par-fr solve overwrites (lum, mol) with 2,500; prk is not in reg
            _write_joint(
                work,
                "par-fr",
                solved=["mol"],
                packs=["mol", "lum"],
                rows=[("lum", (0, 0), "mol", (1, 0), 2500.0)],
                solved_at=200.0,
            )
            reg = self._reg(["lum", "mol", "bef"])
            g = market_zones.Groups(reg, pairs=work)
            lum_mol = [r for r in g.rows["lum"] if r[1] == "mol"]
            lum_bef = [r for r in g.rows["lum"] if r[1] == "bef"]
            self.assertAlmostEqual(sum(r[3] for r in lum_mol), 2000.0, places=9)
            self.assertAlmostEqual(sum(r[3] for r in lum_bef), 1000.0, places=9)
            self.assertAlmostEqual(sum(r[3] for r in g.rows["lum"]), 3000.0, places=9)
            self.assertAlmostEqual(g.rescaled["lum"], 0.8, places=9)
            self.assertEqual(g.stale, {})

            # If par-fr leaves (lum, mol) unchanged at 2,000, parked prk must not cause a phantom rescale
            _write_joint(
                work,
                "par-fr",
                solved=["mol"],
                packs=["mol", "lum"],
                rows=[("lum", (0, 0), "mol", (1, 0), 2000.0)],
                solved_at=200.0,
            )
            g2 = market_zones.Groups(reg, pairs=work)
            self.assertAlmostEqual(sum(r[3] for r in g2.rows["lum"]), 3000.0, places=9)
            self.assertEqual(g2.rescaled, {})
            self.assertEqual(g2.stale, {})


class StaleUnitsTests(unittest.TestCase):
    def test_stale_units_catches_gone_reused_and_missing_neighbours(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            _write_joint(
                work,
                "lum-lu",
                solved=["lum"],
                packs=["lum", "mol", "nef", "sab"],
                rows=[("lum", (0, 0), "mol", (1, 0), 100.0)],
                solved_at=100.0,
            )
            _write_joint(
                work,
                "par-fr",
                solved=["mol", "par"],
                packs=["mol", "par", "lum"],
                rows=[("mol", (1, 0), "par", (2, 0), 500.0)],
                solved_at=200.0,
            )
            units = [
                {"name": "lum-lu", "members": ["lum"], "fixed": ["mol", "maf", "nmu", "sbr"], "country": "LU"},
                {"name": "par-fr", "members": ["mol", "par"], "fixed": ["lum"], "country": "FR"},
            ]
            stale = pair_files.stale_units(work, {"cities": []}, units=units)
            self.assertIn("lum-lu", stale)
            self.assertNotIn("par-fr", stale)
            self.assertEqual(stale["lum-lu"]["missing_packs"], ["maf", "nmu", "sbr"])
            self.assertEqual(stale["lum-lu"]["extra_packs"], ["nef", "sab"])


class UnifiedBordersTests(unittest.TestCase):
    def test_national_factors(self):
        borders.clear_cache()
        b = borders.load()
        self.assertEqual(borders.national("FI", "RU", b), 0.0)
        self.assertEqual(borders.national("RU", "FI", b), 0.0)
        self.assertEqual(tier0.border("FI", "RU"), 0.0)
        self.assertEqual(tier0.border("MX", "US"), 0.08)
        closed = borders.closed(b)
        self.assertIn("FI|RU", closed)
        for pair in ("AM|AZ", "AM|TR", "AZ|GE", "AZ|RU", "BY|UA", "DZ|MA", "IN|PK", "KP|KR", "RU|UA"):
            self.assertIn(pair, closed)
        self.assertEqual(borders.national("US", "CA", b), 0.05)
        self.assertEqual(borders.national("MX", "US", b), 0.08)
        self.assertEqual(borders.national("MY", "SG", b), 0.5)
        self.assertEqual(borders.national("CN", "HK", b), 0.05)
        self.assertEqual(borders.national("FR", "DE", b), 0.07)
        self.assertEqual(borders.national("GB", "IE", b), 0.07)
        self.assertEqual(borders.national("CH", "FR", b), 0.07)
        self.assertEqual(borders.national("IT", "SI", b), 0.05)
        self.assertEqual(borders.national("JP", "KR", b), 0.05)
        self.assertEqual(borders.national("US", "US", b), 1.0)

    def test_commute_reach(self):
        for cc, km in (("jp", 10), ("FR", 16), ("GB", 12), ("IT", 9), ("CH", 10)):
            self.assertEqual(borders.commute_reach(cc), km)
        self.assertEqual(borders.commute_reach("ZZ"), 10)  # a code no country holds, so never listed

    def test_build_uses_country_reach_or_default(self):
        with mock.patch.dict(build_city.CITIES, {"unknown": {"iso2": "ZZ"}}), \
                mock.patch.object(build_city.simbin, "run") as run, \
                mock.patch.object(build_city, "open", mock.mock_open(read_data=b""), create=True):
            for city, km in (("lon", 12), ("par", 16), ("ber", 12), ("tyo", 10), ("aom", 10), ("unknown", 10)):
                with self.subTest(city=city):
                    run.reset_mock()
                    build_city.add_gravity("cells.json", city)
                    run.assert_called_once()
                    args = run.call_args.args[2]
                    flags = dict(zip(args[2::2], map(float, args[3::2])))
                    self.assertEqual(flags["--decay-pow"], 1)
                    self.assertEqual(flags["--decay-km"], km)
                    self.assertEqual(flags["--decay-flat-km"], 0)
                    self.assertEqual(flags["--border-factor"], 1)
        self.assertEqual(build_city.listed_reach({"iso2": "BQ"}), 16)
        for city in ("bal", "bos", "nhv", "nyc", "phl", "pvd", "spf", "wdc", "wor"):
            self.assertEqual(build_city.listed_reach(build_city.CITIES[city]), borders.commute_reach("US"), city)

    def test_longhaul_open_area_and_border_floors(self):
        rule = borders.load_longhaul()
        bdata = borders.load()
        self.assertEqual(len(rule["open_area"]), 32)
        self.assertIn("LI", rule["open_area"])
        self.assertIn("GB", rule["open_area"])
        self.assertEqual(rule["open_area_border"], 0.5)
        self.assertEqual(rule["border_floors"], {})
        self.assertEqual(borders.long_factor(rule, "FR", 0.7, "GB", bdata), 0.5)
        self.assertEqual(borders.long_factor(rule, "DK", 0.8, "SE", bdata), 0.5)
        self.assertEqual(borders.long_factor(rule, "LI", 0.9, "CH", bdata), 0.5)
        self.assertEqual(borders.long_factor(rule, "FI", 0.8, "RU", bdata), 0.0)
        self.assertAlmostEqual(borders.long_factor(rule, "US", 1.0, "CA", bdata), rule["border"], places=12)

        rule_floor = {**rule, "border_floors": {"DE|FR": 0.75}}
        codes = ["DE", "FR", "GB", "US"]
        mat = borders.long_floor_matrix(rule_floor, codes)
        self.assertEqual(mat[0, 1], 0.75)
        self.assertEqual(mat[1, 0], 0.75)
        self.assertEqual(mat[1, 2], 0.5)
        self.assertEqual(mat[2, 3], 0.0)

    def test_border_table_ne_minus_99_and_overseas_clipping(self):
        from shapely.geometry import MultiPolygon, box

        # France: metropolitan square touching DE + French Guiana touching BR
        fr_geom = MultiPolygon([box(2.0, 48.0, 8.0, 50.0), box(-54.0, 3.0, -52.0, 5.0)])
        de_geom = box(8.0, 48.0, 12.0, 50.0)
        br_geom = box(-52.0, 2.0, -48.0, 5.0)
        gb_geom = box(-2.0, 51.0, 1.0, 53.0)
        no_geom = box(10.0, 60.0, 12.0, 62.0)
        se_geom = box(12.0, 60.0, 15.0, 62.0)
        xk_geom = box(20.0, 42.0, 21.0, 43.0)
        rs_geom = box(21.0, 42.0, 22.0, 43.0)
        records = [
            ("FR", "FRA", fr_geom),
            ("DE", "DEU", de_geom),
            ("BR", "BRA", br_geom),
            ("GB", "GBR", gb_geom),
            ("NO", "NOR", no_geom),
            ("SE", "SWE", se_geom),
            ("-99", "KOS", xk_geom),
            ("RS", "SRB", rs_geom),
        ]
        land = border_table.land_pairs_from_records(records)
        self.assertIn("DE|FR", land)
        self.assertIn("NO|SE", land)
        self.assertIn("RS|XK", land)
        self.assertNotIn("BR|FR", land)
        self.assertNotIn("FR|GB", land)
        self.assertFalse(any("-99" in p for p in land))

        oa_land, oa_sea = border_table.classify_open_area(land)
        self.assertIn("DE|FR", oa_land)
        self.assertIn("NO|SE", oa_land)
        self.assertIn("FR|GB", oa_sea)

        # each fixed link under the key its pair has everywhere else, so it adds a land border
        self.assertEqual([k for k in border_table.FIXED_LINKS if k != borders.pair_key(*k.split("|"))], [])


if __name__ == "__main__":
    unittest.main()
