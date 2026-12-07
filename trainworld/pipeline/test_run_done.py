"""A run exits 0 only when it did what it was asked (T-5736: Uzbekistan's 36 rows and the Kurils' khd all parked, the run
exited 0 and the queue recorded both done); pack_gate exits 1 when a pack asked for parks.

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_run_done.py
"""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "tools", HERE.parent / "checks"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import testroot  # noqa: E402
import world_run  # noqa: E402


def row(i, status, order):
    return {"id": i, "name": i.upper(), "status": status, "order": order, "units": {"x": [1]}, "origin": [0, 0]}


class RunEnd(unittest.TestCase):
    def setUp(self):
        root = testroot.make(self)
        (root / "pipeline").mkdir()
        rows = [row("tas", "shipped", 1), row("srv", "parked", 2), row("khd", "gated", 3), row("adj", "built", 4)]
        (root / "pipeline" / "world_plan.json").write_text(json.dumps({"metros": rows}), encoding="utf-8")
        self.run = world_run.Run({"jobs": 1, "root": str(root)})

    def end(self, *a, **k):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                self.run.end(*a, **k)
                code = 0
            except SystemExit as e:
                code = e.code
        return code, out.getvalue()

    def test_every_row_asked_shipped_is_done(self):
        self.run.problem("a sim copy unlike HEAD", note=True)
        self.assertEqual(self.end(["tas"]), (0, ""))

    def test_a_parked_row_is_not_done(self):
        code, out = self.end(["tas", "srv"])
        self.assertEqual(code, 1)
        self.assertIn("not done: not shipped: srv parked", out)

    def test_a_problem_is_not_done_though_every_row_shipped(self):
        self.run.problem("routed drives not rebuilt")
        code, out = self.end(["tas"])
        self.assertEqual(code, 1)
        self.assertIn("1 problems", out)

    def test_no_join_wants_gated_or_further(self):
        self.assertEqual(self.end(["tas", "khd"], "gated")[0], 0)
        self.assertEqual(self.end(["khd", "adj"], "gated")[0], 1)

    def test_a_fault_exits_2_and_a_rebuild_left_short_3(self):
        code, out = self.end(["srv"], undo="restore.py T123 b --go")
        self.assertEqual(code, 3)
        self.assertIn("restore.py T123 b --go", out)
        self.run.report["fault"] = "the gate died"
        self.assertEqual(self.end(["tas"])[0], 2)

    def test_a_row_asked_for_that_is_not_a_plan_row_is_not_done(self):
        self.assertEqual(self.end(["zzz"])[0], 1)

    def freeze_refused(self, pending):
        mock.patch.object(self.run, "commit_outputs").start()
        mock.patch.object(self.run, "step", return_value=(False, 1, {"pending": pending})).start()
        self.addCleanup(mock.patch.stopall)
        self.run.report["rows"] = {"tas": {}}
        with contextlib.redirect_stdout(io.StringIO()):
            self.run.freeze()

    def test_a_freeze_refused_for_rows_elsewhere_is_a_note(self):
        self.freeze_refused(["srv"])
        self.assertEqual((self.end(["tas"])[0], len(self.run.report["notes"])), (0, 1))

    def test_a_freeze_refused_for_its_own_rows_is_a_problem(self):
        self.freeze_refused(["tas", "srv"])
        self.assertEqual(self.end(["tas"])[0], 1)

    def test_reseam_ids_not_registered_is_a_problem(self):
        mock.patch.object(self.run, "registry", return_value={"cities": [{"id": "tas"}]}).start()
        self.addCleanup(mock.patch.stopall)
        self.assertEqual(self.run.reseam_ids(["tas", "zzz"], None), ["tas"])
        self.assertEqual(self.end()[0], 1)

    def test_countries_rows_another_run_claims_are_asked(self):
        self.run.o["countries"] = "UZ"
        for r in (rows := self.run.rows()):
            r["iso2"] = "UZ"
        mock.patch.object(self.run, "rows", return_value=rows).start()
        mock.patch.object(self.run, "claimed", side_effect=lambda r: "other" if r["id"] == "adj" else None).start()
        self.addCleanup(mock.patch.stopall)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.run.select(), [])
        self.assertEqual(self.run.left_out, ["adj"])


class GateExit(unittest.TestCase):
    def setUp(self):
        self.out = testroot.make(self) / "gate"
        import pack_gate
        self.pg = pack_gate
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(pack_gate, "registry", return_value={"tas": {}, "srv": {}}).start()
        verdict = {"tas": "ship", "srv": "park"}
        mock.patch.object(pack_gate, "run", side_effect=lambda c, *a: {"city": c, "verdict": verdict[c], "checks": []}).start()
        mock.patch.object(pack_gate, "summary", side_effect=lambda r: r["city"]).start()

    def gate(self, *ids):
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                self.pg.main([*ids, "--no-rust", "--out", str(self.out)])
                return 0
            except SystemExit as e:
                return e.code

    def test_ship_passes_and_park_or_unregistered_fails(self):
        self.assertEqual(self.gate("tas"), 0)
        self.assertEqual(self.gate("tas", "srv"), 1)
        self.assertEqual(self.gate("tas", "zzz"), 1)
        self.assertTrue((self.out / "srv.json").exists())  # the verdict file is written whatever the exit


if __name__ == "__main__":
    unittest.main()
