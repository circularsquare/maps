"""tasks.py check flags notes/handoff.md past HANDOFF_LINES and notes/handoff-world.md past HANDOFF_WORLD_LINES.
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_handoff_cap.py"""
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


class HandoffCapCheckTest(unittest.TestCase):
    def check(self, files):
        with tempfile.TemporaryDirectory() as tmp:
            r, _ = _make_root(tmp, [])
            for rel, nlines in files.items():
                Path(r.root, rel).write_text("\n".join(["line"] * nlines), encoding="utf-8")
            buf = io.StringIO()
            with mock.patch.object(claude2, "project_dirs", return_value=[]), redirect_stdout(buf):
                code = tasks.cmd_check(r, argparse.Namespace(all=False))
            return code, buf.getvalue()

    def test_at_caps_passes(self):
        code, out = self.check({
            "notes/handoff.md": tasks.HANDOFF_LINES,
            "notes/handoff-world.md": tasks.HANDOFF_WORLD_LINES,
        })
        self.assertEqual(code, 0, out)
        self.assertNotIn("handoff", out)

    def test_over_main_cap_fails(self):
        n = tasks.HANDOFF_LINES + 1
        code, out = self.check({"notes/handoff.md": n})
        self.assertEqual(code, 1)
        self.assertIn(f"notes/handoff.md is {n} lines (keep it to about 80-{tasks.HANDOFF_LINES})", out)
        self.assertNotIn("handoff-world.md", out)

    def test_over_world_cap_fails(self):
        n = tasks.HANDOFF_WORLD_LINES + 1
        code, out = self.check({"notes/handoff-world.md": n})
        self.assertEqual(code, 1)
        self.assertIn(f"notes/handoff-world.md is {n} lines (keep it to about 80-{tasks.HANDOFF_WORLD_LINES})", out)
        self.assertNotIn("notes/handoff.md", out)

    def test_both_over_cap_flags_both(self):
        code, out = self.check({
            "notes/handoff.md": tasks.HANDOFF_LINES + 5,
            "notes/handoff-world.md": tasks.HANDOFF_WORLD_LINES + 3,
        })
        self.assertEqual(code, 1)
        self.assertIn("notes/handoff.md is", out)
        self.assertIn("notes/handoff-world.md is", out)


if __name__ == "__main__":
    unittest.main()
