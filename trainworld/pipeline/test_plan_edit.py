"""T-8162: plan_edit.load_units accepts a free fallback unit and refuses one over held land or another country."""
import importlib.util
import pathlib
import pickle
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from shapely import STRtree
from shapely.geometry import box

PIPE_DIR = pathlib.Path(__file__).resolve().parent
KIT_PATH = PIPE_DIR.parent / "notes" / "T-3688" / "kit" / "plan_edit.py"
if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))


def _load_plan_edit():
    saved_path = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location("plan_edit_kit", KIT_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved_path


class FakePop:
    def inside(self, g):
        return np.zeros(0), np.zeros(0), np.zeros(0)


class PlanEditFallbackTests(unittest.TestCase):
    def _run_load(self, want):
        pe = _load_plan_edit()
        import osm_units
        import plan_sources
        import world_plan

        held_mukim_1 = box(0, 0, 10, 10)
        held_mukim_2 = box(10, 0, 20, 10)
        free_mukim = box(30, 0, 40, 10)        # Temburong mukim, free and in BRN
        adm1_over_held = box(0, 0, 22, 10)     # ADM1 district covering both held mukims
        foreign_unit = box(50, 0, 60, 10)      # mostly on MYS land
        ne = [("BRN", box(0, 0, 45, 15)), ("MYS", box(45, 0, 70, 15))]
        ne_data = (ne, STRtree([g for _, g in ne]))
        doc = {
            "metros": [{"id": "gad", "units": {"BRN": ["m1", "m2"]}}],
            "unit_sources": {"BRN": {"kind": "geoBoundaries", "urls": {}}},
        }
        gb_rows = [
            ("m1", "Gadong", held_mukim_1),
            ("m2", "Berakas", held_mukim_2),
            ("amo", "Amo", free_mukim),
            ("bm", "Brunei-Muara", adm1_over_held),
            ("lim", "Limbang", foreign_unit),
        ]
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(pickle.dumps({"units": [], "sources": {}}))
            state_path = tf.name
        try:
            with (
                mock.patch.object(pe, "STATE", state_path),
                mock.patch.object(pe.shared_lock, "read_json", return_value=doc),
                mock.patch.object(world_plan, "Pop", FakePop),
                mock.patch.object(world_plan, "state_lost", return_value=[]),
                mock.patch.object(world_plan, "de_facto", side_effect=lambda iso, g: g),
                mock.patch.object(plan_sources, "ne_cached", return_value=ne_data),
                mock.patch.object(osm_units, "gb_source", return_value=gb_rows),
            ):
                return pe.load_units("BRN", want=want)
        finally:
            pathlib.Path(state_path).unlink(missing_ok=True)

    def test_free_brunei_mukim_passes(self):
        by = self._run_load({"amo"})
        self.assertIn("amo", by)

    def test_brunei_adm1_over_held_mukims_refused(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run_load({"bm"})
        msg = str(ctx.exception)
        self.assertIn("Brunei-Muara", msg)
        self.assertIn("gad", msg)

    def test_foreign_fallback_unit_refused(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run_load({"lim"})
        self.assertIn("Limbang", str(ctx.exception))
        self.assertIn("another country", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
