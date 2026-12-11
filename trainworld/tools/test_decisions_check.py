"""T-5500: tasks.py check counts long DECISIONS.md entries dated before DECISIONS_LEGACY_BEFORE on one line outside its exit
status, and still fails on a new long one.
    python -m unittest trainworld/tools/test_decisions_check.py"""
import argparse
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import claude2  # noqa: E402
import tasks  # noqa: E402
from test_quiet import _make_root  # noqa: E402

LONG = " ".join(["word"] * (tasks.DECISION_WORDS + 5))


class DecisionsCheckTest(unittest.TestCase):
    def check(self, entries, all_=False):
        with tempfile.TemporaryDirectory() as tmp:
            r, _ = _make_root(tmp, [])
            Path(r.decisions).write_text("# Decisions\n\n" + "".join(f"- {e}\n" for e in entries), encoding="utf-8")
            buf = io.StringIO()
            with mock.patch.object(claude2, "project_dirs", return_value=[]), redirect_stdout(buf):
                code = tasks.cmd_check(r, argparse.Namespace(all=all_))
            return code, buf.getvalue()

    def test_old_long_entries_are_one_uncounted_line(self):
        code, out = self.check([f"2026-11-01 (T-1): {LONG}", f"2026-12-04 (T-2): {LONG}", "2026-12-04 (T-3): short."])
        self.assertEqual(code, 0)
        self.assertNotIn("DECISIONS.md:", out)
        self.assertIn(f"2 DECISIONS.md entries dated before {tasks.DECISIONS_LEGACY_BEFORE} are over", out)

    def test_new_long_entry_still_fails(self):
        code, out = self.check([f"2026-11-01 (T-1): {LONG}", f"{tasks.DECISIONS_LEGACY_BEFORE} (T-9): {LONG}"])
        self.assertEqual(code, 1)
        self.assertIn("DECISIONS.md:4:", out)
        self.assertIn("1 DECISIONS.md entries dated before", out)

    def test_all_lists_old_ones(self):
        code, out = self.check([f"2026-11-01 (T-1): {LONG}"], all_=True)
        self.assertEqual(code, 1)
        self.assertIn("DECISIONS.md:3:", out)

    def test_new_entry_needs_source_in_parenthesis(self):
        d = tasks.DECISIONS_SOURCE_FROM
        code, out = self.check([f"{d} (T-9): picked option A."])
        self.assertEqual(code, 1)
        self.assertIn("DECISIONS.md:3: names no source", out)

        code, out = self.check([
            f"{d} (T-9, ack a-2026-12-11-1): picked option A.",
            f"{d} (her 12-11, T-9): picked option B.",
            f"{d} (Anita, T-9): picked option C.",
            "2026-12-10 (T-1): older entry without source passes.",
            "undated bullet is not flagged.",
        ])
        self.assertEqual(code, 0, out)


if __name__ == "__main__":
    unittest.main()
