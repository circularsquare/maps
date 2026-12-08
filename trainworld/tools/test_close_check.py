"""Unit tests for close_check.py, the done / not done check before archiving (T-5851), with fake reviewers.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_close_check.py
"""
import subprocess
import sys
import unittest
from datetime import date
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import testroot  # noqa: E402
import close_check  # noqa: E402
import tasks  # noqa: E402

TASKS_MD = "# Tasks\n\n## Interface\n\n- T-7 [P2] {L:checks} Some task\n  - Context: x.\n  - Goal: The thing works.\n"
ARCHIVE_MD = "# Archive\n\n" + tasks.ARCHIVE_ANCHOR + "\n"


def answering(text, log):
    def run(brief, patch, out):
        log.append((brief, patch, out))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(f"Evidence.\n\n{text}\n", encoding="utf-8")
    return run


def failing(log):
    def run(brief, patch, out):
        log.append((brief, patch, out))
        return "exit 1: quota"
    return run


class CloseCheck(unittest.TestCase):
    def setUp(self):
        self.tw = testroot.make(self)
        self.maps = self.tw.parent
        (self.tw / "TASKS.md").write_text(TASKS_MD, encoding="utf-8")
        (self.tw / "ARCHIVE.md").write_text(ARCHIVE_MD, encoding="utf-8")
        self.r = tasks.Root(str(self.tw))
        self.tree = self.maps / ".tw-trees" / "t7"
        game = self.tree / "trainworld" / "app" / "src" / "game"
        game.mkdir(parents=True)
        (self.tree / "trainworld" / "a.py").write_text("x = 1\n", encoding="utf-8")
        (game / "registry.json").write_text("{}\n", encoding="utf-8")
        self.git("init", "-q", "-b", "master")
        self.git("add", ".")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
        (self.tree / "trainworld" / "a.py").write_text("x = 2\n", encoding="utf-8")
        (self.tree / "trainworld" / "new.py").write_text("y = 1\n", encoding="utf-8")
        (game / "registry.json").write_text('{"copied": 1}\n', encoding="utf-8")
        (self.tree / "trainworld" / "notes").mkdir()
        (self.tree / "trainworld" / "notes" / "T-7.md").write_text("# T-7\n", encoding="utf-8")
        self.log = []

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.tree), *args], check=True, capture_output=True)

    def check(self, reviewers, rest=None, skip=None):
        return close_check.check(self.r, "T-7", str(self.tree), rest=rest, skip=skip, reviewers=reviewers,
                                 maps=str(self.maps), today=date(2026, 12, 8))

    def test_done_writes_patch_and_brief(self):
        code, msg = self.check([("Neon", answering("**done**", self.log))])
        self.assertEqual((code, msg), (0, "Close check (Neon): done."))
        brief, patch, out = self.log[0]
        self.assertTrue(out.endswith("close-check-T-7-2026-12-08.md"))
        diff = Path(patch).read_text(encoding="utf-8")
        self.assertIn("+x = 2", diff)
        self.assertNotIn("registry.json", diff)
        text = Path(brief).read_text(encoding="utf-8")
        for want in ("- T-7 [P2] {L:checks} Some task", "- Goal: The thing works.", "trainworld/new.py", patch,
                     str(self.tree / "trainworld" / "notes" / "T-7.md"), "\ndone\nnot done: <"):
            self.assertIn(want, text)

    def test_not_done_refuses_unless_rest(self):
        nd = answering("not done: the y half", self.log)
        code, msg = self.check([("Neon", nd)])
        self.assertEqual(code, 1)
        self.assertIn("says not done: the y half (", msg)
        self.assertIn('--left T-7 "<what is left>"', msg)
        self.assertEqual(self.check([("Neon", nd)], rest="T-8"), (0, "Close check (Neon): not done: the y half."))

    def test_falls_back_once_when_neon_fails_or_answers_badly(self):
        for neon in (failing(self.log), answering("VERDICT: PASS", self.log)):
            code, msg = self.check([("Neon", neon), ("Claude Opus", answering("done", self.log))])
            self.assertEqual((code, msg), (0, "Close check (Claude Opus, Neon failed): done."))
            self.assertTrue(self.log[-1][2].endswith("close-check-T-7-2026-12-08-opus.md"))

    def test_both_failing_refuses_and_skip_lands(self):
        code, msg = self.check([("Neon", failing(self.log)), ("Claude Opus", failing(self.log))])
        self.assertEqual(code, 1)
        self.assertIn("Neon: exit 1: quota; Claude Opus: exit 1: quota", msg)
        self.assertIn("--no-close-check", msg)
        self.log.clear()
        code, msg = self.check([("Neon", failing(self.log))], skip="agy down all evening")
        self.assertEqual((code, msg, self.log), (0, "Close check skipped: agy down all evening.", []))


if __name__ == "__main__":
    unittest.main()
