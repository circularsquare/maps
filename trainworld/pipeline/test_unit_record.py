"""A joint solve unit's record (T-5890): kept while its packs and seamless factors are the ones its solve left, dropped
by its join; and the unit backup a failed solve restores from.

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_unit_record.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import unit_record  # noqa: E402

U = {"name": "u1", "members": ["b", "a"], "fixed": ["c"]}


class UnitRecord(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for d in ("pipeline", "data/packs", "data/work/res9"):
            (self.root / d).mkdir(parents=True)
        for i in "abc":
            self.put(i, "solved")
        (self.root / "pipeline/borders.json").write_text(json.dumps({"seamless": []}), encoding="utf-8")

    def put(self, i, text):
        (self.root / f"data/packs/{i}.json").write_text("{}", encoding="utf-8")
        (self.root / f"data/packs/{i}.bin").write_text(text, encoding="utf-8")

    def test_record_holds_until_a_pack_changes(self):
        self.assertFalse(unit_record.done(self.root, U))
        unit_record.record(self.root, U)
        self.assertTrue(unit_record.done(self.root, U))
        self.put("c", "moved")  # a fixed pack the solve read
        self.assertFalse(unit_record.done(self.root, U))

    def test_other_members_or_fixed_solve(self):
        unit_record.record(self.root, U)
        self.assertFalse(unit_record.done(self.root, {**U, "fixed": []}))
        self.assertFalse(unit_record.done(self.root, {**U, "members": ["a"]}))
        self.assertTrue(unit_record.done(self.root, {**U, "members": ["a", "b"]}))  # order is no change

    def test_stale_seamless_factor_solves(self):
        (self.root / "data/packs/a.json").write_text(
            json.dumps({"gravity": {"joint": {"packs": ["a", "c"], "seamless": {"c": 0.5}}}}), encoding="utf-8")
        (self.root / "pipeline/borders.json").write_text(json.dumps({"seamless": [{"a": "a", "b": "c", "factor": 0.5}]}), encoding="utf-8")
        unit_record.record(self.root, U)
        self.assertTrue(unit_record.done(self.root, U))
        (self.root / "pipeline/borders.json").write_text(json.dumps({"seamless": [{"a": "a", "b": "c", "factor": 0.8}]}), encoding="utf-8")
        self.assertFalse(unit_record.done(self.root, U))

    def test_drop_by_member(self):
        u2 = {"name": "c", "members": ["c"], "fixed": ["a"]}
        unit_record.record(self.root, U)
        unit_record.record(self.root, {**U, "name": "b-zz"})  # the same unit under a name it had before
        unit_record.record(self.root, u2)
        unit_record.drop(self.root, ["a"])  # a fixed pack of u2 only: u2 stays
        self.assertFalse(unit_record.done(self.root, U))
        self.assertFalse(unit_record.done(self.root, {**U, "name": "b-zz"}))
        self.assertTrue(unit_record.done(self.root, u2))
        unit_record.drop(self.root, ["c"])
        self.assertFalse((self.root / "data/work/world_run/solved_units.json").exists())

    def test_corrupt_file_is_no_record(self):
        p = self.root / "data/work/world_run/solved_units.json"
        p.parent.mkdir(parents=True)
        p.write_text('{"u1": {"memb', encoding="utf-8")
        self.assertFalse(unit_record.done(self.root, U))
        unit_record.drop(self.root, ["a"])
        unit_record.record(self.root, U)
        self.assertTrue(unit_record.done(self.root, U))

    def test_backup_restore(self):
        bak = self.root / "bak"
        unit_record.backup(self.root, ["a", "b"], bak)
        self.put("a", "after a failed solve")
        unit_record.restore(self.root, ["a", "b"], bak)
        self.assertEqual((self.root / "data/packs/a.bin").read_text(encoding="utf-8"), "solved")


if __name__ == "__main__":
    unittest.main()
