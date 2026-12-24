"""tasks.py check flags notes/handoff.md past HANDOFF_LINES and notes/handoff-world.md past HANDOFF_WORLD_LINES,
and rule files past RULE_FILE_CHARS.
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
        self.assertIn(f"notes/handoff.md is {n} lines (keep it to at most {tasks.HANDOFF_LINES})", out)
        self.assertNotIn("handoff-world.md", out)

    def test_over_world_cap_fails(self):
        n = tasks.HANDOFF_WORLD_LINES + 1
        code, out = self.check({"notes/handoff-world.md": n})
        self.assertEqual(code, 1)
        self.assertIn(f"notes/handoff-world.md is {n} lines (keep it to at most {tasks.HANDOFF_WORLD_LINES})", out)
        self.assertNotIn("notes/handoff.md", out)

    def test_both_over_cap_flags_both(self):
        code, out = self.check({
            "notes/handoff.md": tasks.HANDOFF_LINES + 5,
            "notes/handoff-world.md": tasks.HANDOFF_WORLD_LINES + 3,
        })
        self.assertEqual(code, 1)
        self.assertIn("notes/handoff.md is", out)
        self.assertIn("notes/handoff-world.md is", out)

    def check_rules(self, files):
        with tempfile.TemporaryDirectory() as tmp:
            r, _ = _make_root(tmp, [])
            for rel, size in files.items():
                p = Path(r.root, rel)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x" * size, encoding="utf-8")
            buf = io.StringIO()
            with mock.patch.object(claude2, "project_dirs", return_value=[]), redirect_stdout(buf):
                return tasks.cmd_check(r, argparse.Namespace(all=False)), buf.getvalue()

    def test_rule_files_at_their_limits_pass(self):
        code, out = self.check_rules({p.replace("*", "a"): cap for p, cap in tasks.RULE_FILE_CHARS})
        self.assertEqual(code, 0, out)

    def test_a_full_rule_file_says_to_cut_first(self):
        for pattern, cap in tasks.RULE_FILE_CHARS:
            with self.subTest(pattern=pattern):
                files = {pattern: cap + 1}
                if "*" in pattern:   # the folder counts together
                    files = {pattern.replace("*", "a"): cap // 2, pattern.replace("*", "b"): cap - cap // 2 + 1}
                code, out = self.check_rules(files)
                self.assertEqual(code, 1)
                self.assertIn(f"{pattern}: {cap + 1} characters, over its {cap}. Cut before adding", out)


if __name__ == "__main__":
    unittest.main()
