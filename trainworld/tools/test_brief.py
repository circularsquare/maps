"""Tests for brief.py's line-limit warning (T-5552) and gates line (T-5701).

Run from the maps root:
    venv\Scripts\python.exe -m unittest trainworld/tools/test_brief.py
"""
import argparse
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brief  # noqa: E402

ROOT = os.path.dirname(HERE)


class GateLine(unittest.TestCase):
    def test_changes_are_the_gates_own(self):
        with open(os.path.join(ROOT, "checks", "branch-delta.mjs"), encoding="utf-8") as f:
            listed = re.search(r"export const CHANGES = \[(.*?)\];", f.read()).group(1)
        self.assertEqual(brief.CHANGES, tuple(re.findall(r"\w+", listed)))

    def line(self, kind, change=None, max_branches=None):
        return brief.gate_line(argparse.Namespace(change=change, max_branches=max_branches), kind)

    def test_names_the_change_when_known(self):
        self.assertTrue(self.line("Tooling").endswith("gates.mjs --change tooling"))
        self.assertTrue(self.line("App logic", "feature", 4).endswith("--change feature --max-branches 4"))
        self.assertIn("--change <kind> <kind> is what the work is: fix,", self.line("App logic"))


class LineLimitWarning(unittest.TestCase):
    def test_names_only_files_over_the_limit(self):
        w = brief.line_limit_warning(ROOT, ["fix sim/src/diagram.rs and tools/brief.py"])
        self.assertEqual(len(w), 1)
        self.assertTrue(w[0].startswith("sim/src/diagram.rs is "))
        self.assertIn("over the 2,000-line limit", w[0])

    def test_nothing_mentioned_no_warning(self):
        self.assertEqual(brief.line_limit_warning(ROOT, ["no paths here", ""]), [])


if __name__ == "__main__":
    unittest.main()
