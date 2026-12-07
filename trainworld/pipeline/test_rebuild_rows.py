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


if __name__ == "__main__":
    unittest.main()
