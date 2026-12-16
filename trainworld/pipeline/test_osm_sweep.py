"""An extract's OSM downloads go only when all its rows are shipped and no queued job needs them."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import osm_sweep as sw  # noqa: E402

PY = ["{py}", "-I", "trainworld/pipeline/world_run.py"]


class Sweep(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.osm = Path(self.d.name)
        for e in ("a", "b"):
            (self.osm / f"{e}.osm.pbf").write_bytes(b"x" * 10)
            (self.osm / f"{e}.ways2.npz").write_bytes(b"x" * 5)
            (self.osm / f"{e}.admin.fgb").write_bytes(b"x")
        self.rows = [{"id": "r1", "iso2": "GB", "status": "shipped", "extracts": ["a"]},
                     {"id": "r2", "iso2": "GB", "status": "shipped", "extracts": ["b"]},
                     {"id": "r3", "iso2": "FR", "status": "planned", "extracts": ["b"]}]

    def tearDown(self):
        self.d.cleanup()

    def got(self, jobs=(), state=None, held=lambda e: False):
        return sw.deletable(self.rows, list(jobs), state or {}, self.osm, held)

    def test_all_shipped_and_nothing_queued(self):
        out = self.got()
        self.assertEqual(list(out), ["a"])  # b has a planned row
        self.assertEqual(sorted(n for n, _ in out["a"]), ["a.osm.pbf", "a.ways2.npz"])  # admin.fgb stays

    def test_named_realm_keeps_downloads(self):
        self.assertFalse(self.got([dict(id="job", cmd=PY + ["build", "T-1", "uk-ie"])]))
        self.assertIn("a", self.got([dict(id="job", cmd=PY + ["rebuild", "T-1", "r3"])]))

    def test_queued_job_names_row_or_country(self):
        self.assertEqual(self.got([{"id": "j", "cmd": PY + ["build", "T-1", "r2,r1"]}]), {})
        self.assertEqual(self.got([{"id": "j", "cmd": PY + ["rebuild", "T-1", "GB"]}]), {})
        self.assertEqual(list(self.got([{"id": "j", "cmd": PY + ["build", "T-1", "r2"]}])), ["a"])

    def test_job_that_ended_clean_or_runs_nothing_does_not_hold(self):
        job = {"id": "j", "cmd": PY + ["build", "T-1", "r1"]}
        self.assertEqual(list(self.got([job], {"j": {"status": "done"}})), ["a"])
        self.assertEqual(list(self.got([{"id": "k", "cmd": ["{py}", "check.py"]}])), ["a"])

    def test_folded_job_skipped_and_explicit_rows_kept(self):
        folded = {"id": "b", "cmd": PY + ["build", "T-1", "r1"], "folded_into": "a"}
        self.assertEqual(list(self.got([folded])), ["a"])
        kit = {"id": "k", "cmd": ["powershell", "-File", "kit.ps1"], "rows": ["r1"]}
        self.assertEqual(self.got([kit]), {})

    def test_unresolvable_place_keeps_everything(self):
        self.assertEqual(self.got([{"id": "j", "cmd": PY + ["build", "T-1", "zzz"]}]), {})

    def test_held_extract_stays(self):
        self.assertEqual(self.got(held=lambda e: e == "a"), {})

    def test_go_deletes_and_dry_run_does_not(self):
        say = lambda s: None  # noqa: E731
        sw.sweep(self.rows, self.d.name, self.osm, go=False, say=say)
        self.assertTrue((self.osm / "a.osm.pbf").exists())
        sw.sweep(self.rows, self.d.name, self.osm, go=True, say=say)
        self.assertFalse((self.osm / "a.osm.pbf").exists())
        self.assertTrue((self.osm / "a.admin.fgb").exists())
        self.assertTrue((self.osm / "b.osm.pbf").exists())


if __name__ == "__main__":
    unittest.main()
