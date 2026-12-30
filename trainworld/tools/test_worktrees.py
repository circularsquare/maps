"""Unit tests for worktree ownership and prunable ghost detection (T-5283).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_worktrees.py
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
OPS = TOOLS / "ops"
for p in (str(TOOLS), str(OPS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import handoff  # noqa: E402
import worktrees  # noqa: E402


class ParsePorcelainTests(unittest.TestCase):
    def test_parses_live_and_prunable_entries(self):
        porcelain = (
            "worktree C:/maps\n"
            "HEAD 1111\n"
            "branch refs/heads/master\n\n"
            "worktree C:/maps/.tw-trees/live-a\n"
            "HEAD 2222\n"
            "branch refs/heads/tw/live-a\n\n"
            "worktree C:/maps/.tw-trees/ghost-a\n"
            "HEAD 3333\n"
            "branch refs/heads/tw/ghost-a\n"
            "prunable gitdir file points to non-existent location\n\n"
            "worktree C:/maps/.tw-trees/ghost-b\n"
            "HEAD 4444\n"
            "detached\n"
            "prunable\n"
        )
        entries = worktrees.parse_porcelain(porcelain)
        self.assertEqual(len(entries), 4)
        self.assertNotIn("prunable", entries[1])
        self.assertIn("prunable", entries[2])
        self.assertIn("prunable", entries[3])


class HandoffSectionTreesTests(unittest.TestCase):
    def test_section_trees_lists_agents_and_ghosts_without_git_calls(self):
        now = 1_800_000_000.0
        old = now - 50 * 3600
        fresh = now - 3600
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            porcelain = "\n\n".join([
                f"worktree {root}\nbranch refs/heads/master",
                f"worktree {root / '.tw-trees' / 'owned-tree'}\nbranch refs/heads/tw/owned-tree",
                f"worktree {root / '.tw-trees' / 'kept-tree'}\nbranch refs/heads/tw/kept-tree",
                f"worktree {root / '.tw-trees' / 'stale-live'}\nbranch refs/heads/tw/stale-live",
                f"worktree {root / '.tw-trees' / 'fresh-live'}\nbranch refs/heads/tw/fresh-live",
                f"worktree {root / '.tw-trees' / 'ghost-a'}\nbranch refs/heads/tw/ghost-a\nprunable missing",
                f"worktree {root / '.tw-trees' / 'ghost-b'}\nbranch refs/heads/tw/ghost-b\nprunable missing",
            ])

            called_paths = []

            def fake_git(cwd, *args):
                called_paths.append(cwd)
                if args[:2] == ("worktree", "list"):
                    return porcelain
                if args[:2] == ("rev-list", "--count"):
                    return "0"
                if args[:1] == ("status",):
                    return ""
                if args[:1] == ("log",):
                    return str(int(old if "fresh-live" not in cwd else fresh))
                return ""

            out = []
            board = {"agents": [{"name": "ag1", "tree": "owned-tree"}]}
            with mock.patch.object(handoff, "git", side_effect=fake_git):
                handoff.section_trees(str(root), board, out, [], now=now)

            text = "\n".join(out)
            self.assertIn("ag1", next(line for line in out if "  owned-tree " in line))
            self.assertIn("no agent on the board", next(line for line in out if "  fresh-live " in line))
            self.assertIn("prunable ghost git worktree entries (2): ghost-a, ghost-b", text)
            self.assertFalse(any("ghost-" in p for p in called_paths))


if __name__ == "__main__":
    unittest.main()
