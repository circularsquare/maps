"""Test for brief.py's over-limit file warning (T-5552).

Run from the maps root:
    venv\Scripts\python.exe -m unittest trainworld/tools/test_brief.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brief  # noqa: E402

ROOT = os.path.dirname(HERE)


class OverLimitWarning(unittest.TestCase):
    def test_names_only_files_over_the_limit(self):
        w = brief.over_limit_warning(ROOT, ["fix sim/src/diagram.rs and tools/brief.py"])
        self.assertEqual(len(w), 1)
        self.assertTrue(w[0].startswith("sim/src/diagram.rs is "))
        self.assertIn("over the 2,000-line limit", w[0])

    def test_nothing_mentioned_no_warning(self):
        self.assertEqual(brief.over_limit_warning(ROOT, ["no paths here", ""]), [])


if __name__ == "__main__":
    unittest.main()
