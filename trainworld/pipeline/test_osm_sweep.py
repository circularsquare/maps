"""An extract's OSM downloads go only when nothing may still build from it (docs/world-run.md "The 15 GB cap")."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_record  # noqa: E402
import osm_sweep as sw  # noqa: E402

PY = ["{py}", "-I", "trainworld/pipeline/world_run.py"]


class Sweep(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tw = Path(d.name)
        self.osm, self.packs = self.tw / "osm", self.tw / "data/packs"
        self.osm.mkdir()
        self.packs.mkdir(parents=True)
        for e in ("a", "b"):
            (self.osm / f"{e}.osm.pbf").write_bytes(b"x" * 10)
            (self.osm / f"{e}.ways2.npz").write_bytes(b"x" * 5)
            (self.osm / f"{e}.admin.fgb").write_bytes(b"x")
        self.rows = [{"id": "r1", "iso2": "GB", "status": "shipped", "extracts": ["a"]},
                     {"id": "r2", "iso2": "GB", "status": "shipped", "extracts": ["b"]},
                     {"id": "r3", "iso2": "FR", "status": "planned", "extracts": ["b"]}]

    def got(self, jobs=(), state=None, **kw):
        return sw.deletable(self.rows, list(jobs), state or {}, self.osm, self.packs, **kw)

    def sweep(self, go, rows=None):
        return sw.sweep(rows or (lambda: self.rows), self.tw, self.osm, go, say=lambda s: None)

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

    def test_queued_solve_keeps_nothing(self):
        self.rows[2]["status"] = "gated"
        for names in ("r3", "GB", "zzz"):  # zzz: not in the registry
            with self.subTest(names=names):
                self.assertEqual(list(self.got([{"id": "j", "rows": ["r3"], "cmd": PY + ["solve", "T-1", names]}])), ["a", "b"])

    def test_held_extract_stays(self):
        with sw.shared_lock.held("extract-a", root=self.tw):
            for go in (False, True):
                self.assertEqual(self.sweep(go), 0)
        self.assertTrue((self.osm / "a.osm.pbf").exists())

    def test_run_that_starts_after_the_first_look_keeps_its_extract(self):
        def planned():
            self.rows[0]["status"] = "planned"

        def locked():
            lock = sw.shared_lock.held("extract-a", root=self.tw)
            lock.__enter__()
            self.addCleanup(lock.__exit__, None, None, None)
        for start in (planned, locked):
            with self.subTest(start=start.__name__):
                self.rows[0]["status"] = "shipped"
                looks = []

                def rows():
                    now = [dict(r) for r in self.rows]
                    if not looks:
                        start()
                    looks.append(1)
                    return now
                self.assertEqual(self.sweep(True, rows), 0)
                self.assertTrue((self.osm / "a.osm.pbf").exists())
                self.assertEqual(len(looks), 2 if start is planned else 1)

    def test_row_waiting_for_the_solve_frees_its_extract(self):
        for status, kept in (("gated", False), ("held", False), ("planned", True)):
            with self.subTest(status=status):
                self.rows[2]["status"] = status
                self.assertEqual("b" in self.got(), not kept)
        self.rows[2]["status"] = "gated"
        self.assertEqual(list(self.got(busy=lambda r: r["id"] == "r3")), ["a"])  # a live run claims it

    def test_parked_row_keeps_its_extract_once_its_inputs_change(self):
        for ext in (".json", ".bin", ".boundary.geojson", ".places.json"):
            (self.packs / f"r3{ext}").write_text("{}", encoding="utf-8")
        row = self.rows[2]
        row.update(status="parked", origin=[0, 0])
        row["run"] = gate_record.built_record(self.packs, row)
        self.assertIn("b", self.got())
        row["origin"] = [9, 9]
        self.assertNotIn("b", self.got())

    def test_extract_without_a_row_goes_unless_held_or_a_job_is_unresolved(self):
        (self.osm / "asia_sea.osm.pbf").write_bytes(b"x")
        self.assertEqual(self.got()["asia_sea"], [("asia_sea.osm.pbf", 1)])
        with sw.shared_lock.held("extract-asia_sea", root=self.tw):
            self.sweep(True)
        self.assertTrue((self.osm / "asia_sea.osm.pbf").exists())
        self.assertEqual(self.got([{"id": "j", "cmd": PY + ["build", "T-1", "zzz"]}]), {})

    def test_row_is_matched_by_the_file_spelling_of_its_extract(self):
        (self.osm / "africa_nigeria.osm.pbf").write_bytes(b"x")
        self.rows[2]["extracts"] = ["africa/nigeria"]
        self.assertEqual(list(self.got()), ["a", "b"])

    def test_parts_run_fetches_again_a_kept_copy_a_sweep_took(self):
        import parts_run
        again = str(self.osm / "again.osm.pbf")
        Path(again).write_bytes(b"x")
        with mock.patch.object(parts_run, "fetch", return_value=again) as fetch, \
                mock.patch.object(parts_run.routes, "read_ways", return_value="ways"):
            self.assertEqual(parts_run.load_ways("a", str(self.osm / "gone.osm.pbf"))[0], "ways")
        fetch.assert_called_once_with("a")

    def test_parts_run_looks_again_after_waiting_for_a_big_read(self):
        import parts_run
        kept, again = self.osm / "a.osm.pbf", self.tw / "dl/a.osm.pbf"
        big = mock.Mock()
        big.acquire.side_effect = kept.unlink
        with mock.patch.object(parts_run, "fetch", return_value=str(again)), mock.patch.object(parts_run, "_big", big), \
                mock.patch.object(parts_run, "BIG_PBF", 1), mock.patch.object(parts_run, "DL", str(again.parent)), \
                mock.patch.object(parts_run.routes, "OSM", ""), mock.patch.object(parts_run.routes, "read_ways") as read:
            read.side_effect = lambda *a, **kw: self.assertEqual(parts_run.routes.OSM, str(again.parent))
            parts_run.load_ways("a", str(kept))
        read.assert_called_once_with("a", keep_pbf=False, cache=False)

    def test_go_deletes_and_dry_run_does_not(self):
        self.assertEqual(self.sweep(False), 15)
        self.assertTrue((self.osm / "a.osm.pbf").exists())
        self.assertEqual(self.sweep(True), 15)
        self.assertFalse((self.osm / "a.osm.pbf").exists())
        self.assertTrue((self.osm / "a.admin.fgb").exists())
        self.assertTrue((self.osm / "b.osm.pbf").exists())


if __name__ == "__main__":
    unittest.main()
