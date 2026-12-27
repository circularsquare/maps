"""The publish comparison uses frozen values, including merges and pending rebuilds."""
import contextlib
import io
import json
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import freeze  # noqa: E402
from test_freeze_carry import Scratch, make_drives  # noqa: E402


class FreezeMoved(Scratch):
    def setUp(self):
        super().setUp()
        self.r.registry("abcde")
        self.registry = self.r.read("app/src/game/registry.json")
        self.cities = self.registry["cities"]
        self.rows = self.r.read("app/src/game/market-rows.json")
        for city in self.cities:
            city.update(country="GB", localTrips=100)
            self.rows[city["id"]].update(near=[], commute=[])
            self.header(city["id"], 100)
        self.register("abcd")
        self.pages = {"live": "2026-11-25"}
        served = mock.patch.object(freeze, "served", return_value=self.pages)
        served.start()
        self.addCleanup(served.stop)

    def header(self, z, pop, jobs=50):
        freeze.shared_lock.write_atomic(self.r.p / f"data/packs/{z}.json",
                                        json.dumps({"totals": {"pop": pop, "jobs": jobs}}))

    def register(self, ids):
        self.r.write("app/src/game/registry.json", {**self.registry, "cities": [c for c in self.cities if c["id"] in ids]})
        self.r.write("app/src/game/market-rows.json", {z: self.rows[z] for z in ids})
        freeze.shared_lock.write_atomic(self.r.p / "data/packs/market-drives.bin", make_drives(ids))

    def publish(self):
        path = self.frozen()
        freeze.mark_uploaded(path, self.pages["live"])
        return path

    def test_unchanged_has_no_report_file(self):
        self.publish()
        path = self.frozen()
        self.assertIn("nothing over 20%", freeze.moved_line(freeze.read_manifest(path), path))
        self.assertFalse((path / "moved.md").exists())

    def test_people_both_directions_and_exact_bar(self):
        self.publish()
        for z, pop in zip("abcd", (121, 119, 79, 81)):
            self.header(z, pop)
        path = self.frozen()
        self.assertEqual(freeze.read_manifest(path)["moved"]["moved"], 2)
        md = (path / "moved.md").read_text(encoding="utf-8")
        self.assertIn("100 -> 121 (+21%)", md)
        self.assertIn("100 -> 79 (-21%)", md)
        for n in (80, 120):
            self.assertFalse(freeze.movement(100, n)[1])

    def test_zero_jobs_and_trips_with_identical_headers(self):
        self.header("c", 100, 0)
        self.publish()
        self.header("c", 100, 1)
        self.rows["a"].update(near=[[0, 100], [1, 5]], commute=[[0, 200], [1, 3]])
        self.rows["b"]["commute"] = [[0, 2]]
        self.cities[3]["localTrips"] = 150
        self.register("abcd")
        path = self.frozen()
        md = (path / "moved.md").read_text(encoding="utf-8")
        self.assertIn("A (a) | same | same | same | 0 -> 10", md)
        self.assertIn("B (b) | same | same | same | 0 -> 5", md)
        self.assertIn("C (c) | same | 0 -> 1", md)
        self.assertIn("D (d) | same | same | 100 -> 150", md)

    def test_rounded_zero_has_no_sign(self):
        for n in (9999, 10001):
            self.assertTrue(freeze.movement(10000, n)[0].endswith(" (0%)"))

    def test_forced_retirement_distinguishes_absent_and_unregistered_successors(self):
        self.publish()
        self.register("ab")
        self.r.successors({"c": "x"})
        md = (self.frozen(force=True) / "moved.md").read_text(encoding="utf-8")
        self.assertIn("C (c) | 100 | successor x not in this freeze", md)
        self.assertIn("D (d) | 100 | no successor", md)

    def test_merge_reads_surviving_header_and_lists_addition_and_retirement(self):
        old = self.publish()
        self.register("ace")
        self.r.successors({"b": "x", "x": "c", "d": None})
        path = self.frozen()
        man = freeze.read_manifest(path)
        self.assertEqual(man["files"]["packs/c.json"], freeze.read_manifest(old)["files"]["packs/c.json"])
        self.assertEqual(man["moved"], dict(against=old.name, channel="live", prefix=self.pages["live"],
                                            moved=1, added=1, retired=1))
        md = (path / "moved.md").read_text(encoding="utf-8")
        self.assertIn("C (c) | 200 -> 100 (-50%) | 100 -> 50 (-50%)", md)
        self.assertIn("D (d) | 100 | no successor", md)
        self.assertIn("E (e) | 100 | 50 | 100 | 0", md)

    def test_carried_values_and_incomplete_carry(self):
        self.publish()
        self.header("d", 300)
        self.cities[3]["localTrips"] = 200
        self.register("abcd")
        self.frozen()
        self.register("abc")
        self.r.plan({"d": "built"})
        path = self.frozen()
        self.assertIn("D (d) | 100 -> 300", (path / "moved.md").read_text(encoding="utf-8"))
        with freeze.edit_manifest(path) as man:
            man["carried"]["d"]["files"] = False
            freeze.record_moves(path, man)
        self.assertIn("D (d) | - | - | 100 -> 200", (path / "moved.md").read_text(encoding="utf-8"))

    def test_refresh_warns_then_removes_stale_report(self):
        self.publish()
        self.pages["beta"] = "2026-12-13"
        self.header("b", 300)
        path = self.frozen()
        warning = freeze.read_manifest(path)["moved"]["warning"]
        self.assertIn("beta's 2026-12-13 has no freeze", warning)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            freeze.main(["moved", "--root", str(self.r.p)])
        self.assertTrue(out.getvalue().startswith(warning))
        self.assertTrue((path / "moved.md").read_text(encoding="utf-8").startswith(out.getvalue()))
        self.pages.clear()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            freeze.main(["moved", path.name, "--root", str(self.r.p)])
        self.assertIn("no published freeze to compare with", out.getvalue())
        self.assertFalse((path / "moved.md").exists())

    def test_failed_comparison_still_freezes(self):
        with mock.patch.object(freeze, "moved", side_effect=ValueError("bad figures")):
            path = self.frozen()
        man = freeze.read_manifest(path)
        self.assertTrue(man["publishable"])
        self.assertEqual(man["moved"], {"error": "bad figures"})
        self.assertEqual(freeze.moved_line(man, path), "moved: not worked out (bad figures)")
