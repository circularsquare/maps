"""The old-cache check takes only the files a build writes for its own row (T-5605: row bgc parked on the UK's
lad_dec2023_uk_bgc.geojson).

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_row_caches.py
"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import row_caches  # noqa: E402
import world_run  # noqa: E402


class RowCaches(unittest.TestCase):
    def test_shared_file_ending_in_the_id_is_not_the_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tier0 = root / "data/raw/tier0"
            tier0.mkdir(parents=True)
            shared = [tier0 / "lad_dec2023_uk_bgc.geojson", tier0 / "itl3_jan2025_uk_bgc.geojson"]
            own = tier0 / row_caches.LSOAS.format("bgc")
            for p in shared + [own]:
                p.write_text("x")
                os.utime(p, (1e9, 1e9))
            with mock.patch.object(world_run, "REAL", root):
                run = world_run.Run({"jobs": 1, "root": d})
                self.assertEqual(run.reused_caches("bgc", time.time()), [own.name])
                run.clear_row_caches("bgc")
            self.assertEqual([p.exists() for p in shared + [own]], [True, True, False])

    def test_pages_of_the_row_only(self):
        with tempfile.TemporaryDirectory() as d:
            ca = Path(d) / "data/raw/ca"
            ca.mkdir(parents=True)
            for n in ("da_ott_0.json", "da_ott_2000.json", "ct_ott_0.json", "da_otta_0.json", "da_ott_x_0.json"):
                (ca / n).write_text("x")
            self.assertEqual(sorted(p.name for p in row_caches.existing("ott", d, d)), ["ct_ott_0.json", "da_ott_0.json", "da_ott_2000.json"])

    def test_a_file_of_other_units_is_not_reused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dus_kreise.geojson"
            self.assertFalse(row_caches.holds_units(p, lambda q: q["ars"], ["05111"]))
            p.write_text(json.dumps({"features": [{"properties": {"ars": a}} for a in ("05111", "05116")]}))
            self.assertTrue(row_caches.holds_units(p, lambda q: q["ars"], ["05116", "05111"]))
            for units in (["05111"], ["05111", "05116", "05158"]):
                self.assertFalse(row_caches.holds_units(p, lambda q: q["ars"], units))


if __name__ == "__main__":
    unittest.main()
