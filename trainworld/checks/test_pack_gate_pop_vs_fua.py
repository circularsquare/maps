"""T-5810: whole-unit rows have no upper limit on pop_vs_fua, keeping the lower limits; other metros keep both.

    venv\\Scripts\\python.exe -m unittest trainworld/checks/test_pack_gate_pop_vs_fua.py
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "pipeline"))
import pack_gate as G  # noqa: E402


def _fig(pop, fua_pop, row, *, ghsl_pop=True):
    return {
        "read_pack": {"ok": True, "detail": "ok"},
        "water": None,
        "osm_mask": True,
        "pop": pop,
        "plan_people": pop,
        "fua": (fua_pop, ["Test FUA"]),
        "ghsl_pop": ghsl_pop,
        "ghsl": pop,
        "kind": "city",
        "near_main_piece_pop_share": 1.0,
        "pieces": 1,
        "area_km2": 500.0,
        "jobs_per_resident": 0.45,
        "top_cell_jobs": 1000.0,
        "top_cell_at": [0.0, 0.0],
        "proxy_jobs": False,
        "top_cell_jobs_share": 0.01,
        "top_zone_jobs_share": 0.1,
        "top_zone_at": [0.0, 0.0],
        "mean_commute_km": 10.0,
        "hospital": {"skip": "none"},
        "osm": {"skip": "none"},
        "whole_units": G.whole_units_row(row),
    }


def _pop_vs_fua(fig):
    checks = G.checks_of("tst", fig, None, None)
    return next(c for c in checks if c["name"] in ("pop_vs_fua", "pop_vs_fua_other"))


class PopVsFuaWholeUnits(unittest.TestCase):
    def test_whole_unit_row_has_no_upper_limit_and_keeps_lower(self):
        whole_row = {"id": "ang", "units": {"PH": ["PH035401"]}}
        metro_row = {"id": "bos"}

        self.assertTrue(G.whole_units_row(whole_row))
        self.assertFalse(G.whole_units_row(metro_row))
        self.assertFalse(G.whole_units_row(None))

        # Whole-unit row: 2.2 passes (no upper fail or warn), 0.75 warns, 0.6 fails
        self.assertEqual(_pop_vs_fua(_fig(2_200_000, 1_000_000, whole_row))["status"], "PASS")
        self.assertEqual(_pop_vs_fua(_fig(750_000, 1_000_000, whole_row))["status"], "WARN")
        self.assertEqual(_pop_vs_fua(_fig(600_000, 1_000_000, whole_row))["status"], "FAIL")

        # Census-built whole-unit row: 2.2 passes (no upper warn), 0.75 still warns
        self.assertEqual(_pop_vs_fua(_fig(2_200_000, 1_000_000, whole_row, ghsl_pop=False))["status"], "PASS")
        self.assertEqual(_pop_vs_fua(_fig(750_000, 1_000_000, whole_row, ghsl_pop=False))["status"], "WARN")

        # Non-whole-unit metro row: 1.6 still fails
        self.assertEqual(_pop_vs_fua(_fig(1_600_000, 1_000_000, metro_row))["status"], "FAIL")
        self.assertEqual(_pop_vs_fua(_fig(1_600_000, 1_000_000, None))["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
