"""--rebuild takes a row a failed run left built and builds it afresh; a gated or claimed row stays refused (T-5711:
Spain's retry refused on "mad: built; bar: built").

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_rebuild_rows.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import world_run  # noqa: E402


def row(i, status, order):
    return {"id": i, "name": i.upper(), "status": status, "order": order, "units": {"x": [1]}, "origin": [0, 0]}


class RebuildRows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "pipeline").mkdir()
        self.rows = [row("mad", "built", 1), row("bar", "parked", 2), row("vlc", "shipped", 3), row("sev", "gated", 4)]
        (root / "pipeline" / "world_plan.json").write_text(json.dumps({"metros": self.rows}), encoding="utf-8")
        self.run = world_run.Run({"jobs": 1, "root": str(root), "rebuild": "T-5711"})
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(self.run, "registry", return_value={"cities": [{"id": "vlc"}]}).start()

    def take(self, ids, busy=None):
        self.run.o["rows"] = ids
        return self.run.rebuild_rows(self.run.rows(), busy or {})

    def test_built_rows_are_taken_and_set_planned_at_the_claim(self):
        rows = self.take("mad,bar,vlc")
        self.assertEqual([r["id"] for r in rows], ["mad", "bar", "vlc"])
        kept = self.run.claim(rows)
        self.assertEqual([r["status"] for r in kept], ["planned"] * 3)  # build_row clears their caches
        plan = {r["id"]: r for r in self.run.rows()}
        self.assertEqual({i: (plan[i]["status"], plan[i]["run"]["rebuilt_from"]) for i in ("mad", "bar", "vlc")},
                         {"mad": ("planned", "built"), "bar": ("planned", "parked"), "vlc": ("planned", "shipped")})

    def test_gated_and_claimed_rows_are_still_refused(self):
        with self.assertRaises(SystemExit) as e:
            self.take("mad,sev", busy={"mad": "20261207-1"})
        self.assertIn("mad: claimed by live run 20261207-1", str(e.exception))
        self.assertIn("sev: gated (join it first)", str(e.exception))


class UnchangedParks(unittest.TestCase):
    """T-5719: a parked row is not built again while nothing changed since it parked (Mapun parked three times)."""

    def setUp(self):
        sys.path.insert(0, str(HERE.parent / "tools"))
        import testroot
        root = testroot.make(self)
        (root / "pipeline").mkdir()
        (root / "pipeline" / "world_plan.json").write_text(json.dumps({"metros": [row("mpn", "built", 1), row("ang", "built", 2)]}),
                                                           encoding="utf-8")
        self.run = world_run.Run({"jobs": 1, "root": str(root), "rows": "mpn,ang"})
        self.run.park("mpn", "routes failed: IndexError", streak=False)

    def picked(self, **o):
        self.run.o.update(o)
        self.run.report.pop("skipped", None)
        return [r["id"] for r in self.run.select()]

    def test_unchanged_park_is_skipped_until_a_change_or_a_why(self):
        self.assertEqual(self.picked(), ["ang"])
        self.assertIn("routes failed", self.run.report["skipped"]["mpn"])
        with self.assertRaises(SystemExit):
            self.picked(retry_unchanged="again")
        self.assertEqual(self.picked(retry_unchanged="T-5718 landed: drive_tables no longer indexes past the end"), ["mpn", "ang"])
        del self.run.o["retry_unchanged"]
        self.run.set_row("mpn", run_batch="x", steps={"routes": 3})  # its own outcome is no change
        self.assertEqual(self.picked(), ["ang"])
        with self.run.held("plan", "test"):
            doc = self.run.plan_doc()
            doc["metros"][0]["gate_relax"] = {"pop_vs_fua": "T-5718"}
            world_run.shared().write_atomic(self.run.plan_path, json.dumps(doc))
        self.assertEqual(self.picked(), ["mpn", "ang"])

    def test_a_fix_landing_mid_run_counts_as_a_change(self):
        self.run.code = "the code at the run's start, before the fix"
        self.run.park("mpn", "routes failed: IndexError", streak=False)
        self.assertEqual(self.picked(), ["mpn", "ang"])


class Stamp(unittest.TestCase):
    """simbin.ran_on changes with a code landing, not with the json runs commit."""

    def test_code_counts_run_outputs_do_not(self):
        import subprocess
        import simbin
        sys.path.insert(0, str(HERE.parent / "tools"))
        import testroot
        root = testroot.make(self)
        (root / "pipeline").mkdir()

        def commit(rel, text):
            (root / rel).write_text(text, encoding="utf-8")
            for args in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", rel]):
                subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
            return simbin.ran_on(root, {"id": "j"})
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        first = commit("pipeline/routes.py", "a = 1\n")
        self.assertEqual(commit("pipeline/world_plan.json", "{}\n"), first)
        self.assertNotEqual(commit("pipeline/routes.py", "a = 2\n"), first)


if __name__ == "__main__":
    unittest.main()
