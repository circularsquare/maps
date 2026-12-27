"""Unit tests for stale unowned worktree and prunable ghost detection (T-5283).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_worktrees.py
"""
import json
import os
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

import check_resources  # noqa: E402
import handoff  # noqa: E402
import worktrees  # noqa: E402


def _make_maps(tmp, *, agents=(), handoff_text=""):
    root = Path(tmp)
    notes = root / "trainworld" / "notes"
    notes.mkdir(parents=True, exist_ok=True)
    (notes / "board-live.json").write_text(json.dumps({"agents": list(agents)}), encoding="utf-8")
    if handoff_text is not None:
        (notes / "handoff.md").write_text(handoff_text, encoding="utf-8")
    (root / ".tw-trees").mkdir(exist_ok=True)
    return root


def _mk_tree_dir(root, name, ts):
    d = root / ".tw-trees" / name
    d.mkdir(parents=True, exist_ok=True)
    os.utime(d, (ts, ts))
    return d


class ParseTreesKeptTests(unittest.TestCase):
    def test_real_handoff_line_ignores_parens_and_second_sentence(self):
        text = (
            "## Only a person knows\n"
            "- Trees kept: `_seed`, `busmerge-subzones` (`T-3993`, parked). "
            "Hook file edits (`.claude/hooks`, `.agents/hooks`) land by hand in the main tree.\n"
        )
        self.assertEqual(worktrees.parse_trees_kept(text), {"_seed", "busmerge-subzones"})

    def test_variants(self):
        self.assertEqual(worktrees.parse_trees_kept("- Trees kept: alpha (old) and beta-2.\n"), {"alpha", "beta-2"})
        self.assertEqual(worktrees.parse_trees_kept("**Trees kept**: `foo`, `bar.1`\n"), {"foo", "bar.1"})
        self.assertEqual(worktrees.parse_trees_kept("- Trees kept: none.\n"), set())
        self.assertEqual(worktrees.parse_trees_kept(""), set())

    def test_keep_trees_line_with_version_dots(self):
        line = "Keep trees: r051 (a hotfix may be cut from it), t5900 (only 0.4.7.4 build with matching data), round-bench\n"
        self.assertEqual(worktrees.parse_trees_kept(line), {"r051", "t5900", "round-bench"})
        self.assertEqual(worktrees.parse_trees_kept("- Keep trees: alpha, beta.\n"), {"alpha", "beta"})
        self.assertEqual(worktrees.parse_trees_kept("**Keep trees**: `foo`\n"), {"foo"})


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


class ScanTests(unittest.TestCase):
    def test_skips_build_folders_kept_owned_and_fresh(self):
        now = 1_800_000_000.0
        old = now - 72 * 3600
        fresh = now - 2 * 3600
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_maps(
                tmp,
                agents=[{"name": "worker-1", "tree": "owned-old"}],
                handoff_text="- Trees kept: `busmerge-subzones` (`T-3993`, parked).\n",
            )
            _mk_tree_dir(root, "_build", old)
            _mk_tree_dir(root, "busmerge-subzones", old)
            _mk_tree_dir(root, "owned-old", old)
            _mk_tree_dir(root, "fresh-unowned", fresh)
            entries = [
                {"worktree": str(root), "branch": "refs/heads/master"},
                {"worktree": str(root / ".tw-trees" / "owned-old"), "branch": "refs/heads/tw/owned-old"},
                {"worktree": str(root / ".tw-trees" / "fresh-unowned"), "branch": "refs/heads/tw/fresh-unowned"},
            ]
            rep = worktrees.scan(str(root), now=now, worktree_entries=entries)
            self.assertEqual(rep["stale"], [])
            self.assertEqual(rep["prunable"], [])
            self.assertEqual(rep["flagged_count"], 0)
            self.assertEqual(rep["total_tw_dirs"], 3)
            self.assertIn("none stale", worktrees.format_note(rep))

    def test_flags_stale_registered_unregistered_and_prunable(self):
        now = 1_800_000_000.0
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_maps(tmp, handoff_text="- Trees kept: `_seed`.\n")
            _mk_tree_dir(root, "old-reg", now - 48 * 3600)
            _mk_tree_dir(root, "old-orphan", now - 30 * 3600)
            entries = [
                {"worktree": str(root), "branch": "refs/heads/master"},
                {"worktree": str(root / ".tw-trees" / "old-reg"), "branch": "refs/heads/tw/old-reg"},
                {"worktree": str(root / ".tw-trees" / "ghost-1"), "branch": "refs/heads/tw/ghost-1", "prunable": "missing"},
                {"worktree": str(root / ".tw-trees" / "ghost-2"), "branch": "refs/heads/tw/ghost-2", "prunable": "missing"},
            ]
            rep = worktrees.scan(str(root), now=now, worktree_entries=entries)
            stale_map = {s["name"]: s for s in rep["stale"]}
            self.assertEqual(set(stale_map), {"old-reg", "old-orphan"})
            self.assertTrue(stale_map["old-reg"]["registered"])
            self.assertFalse(stale_map["old-orphan"]["registered"])
            self.assertEqual([p["name"] for p in rep["prunable"]], ["ghost-1", "ghost-2"])
            self.assertEqual(rep["flagged_count"], 4)
            note = worktrees.format_note(rep)
            self.assertIn("stale >24h unowned (2)", note)
            self.assertIn("old-reg", note)
            self.assertIn("old-orphan", note)
            self.assertIn("prunable ghosts (2): ghost-1, ghost-2", note)

    def test_prunable_existing_dir_not_double_counted(self):
        now = 1_800_000_000.0
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_maps(tmp)
            _mk_tree_dir(root, "broken-ghost", now - 72 * 3600)
            entries = [
                {"worktree": str(root), "branch": "refs/heads/master"},
                {"worktree": str(root / ".tw-trees" / "broken-ghost"), "prunable": "missing gitdir"},
            ]
            rep = worktrees.scan(str(root), now=now, worktree_entries=entries)
            self.assertEqual(rep["stale"], [])
            self.assertEqual(len(rep["prunable"]), 1)
            self.assertEqual(rep["flagged_count"], 1)

    def test_stale_hours_override_keeps_default_24h(self):
        now = 1_800_000_000.0
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_maps(tmp)
            _mk_tree_dir(root, "tree-13h", now - 13 * 3600)
            entries = [{"worktree": str(root), "branch": "refs/heads/master"}]
            self.assertEqual(worktrees.scan(str(root), now=now, worktree_entries=entries)["stale"], [])
            rep = worktrees.scan(str(root), now=now, stale_hours=12, worktree_entries=entries)
            self.assertEqual([s["name"] for s in rep["stale"]], ["tree-13h"])


class CheckResourcesRowTests(unittest.TestCase):
    def test_stale_row_flags_only_when_nonzero(self):
        now = 1_800_000_000.0
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_maps(tmp)
            _mk_tree_dir(root, "fresh-one", now - 3600)
            entries = [{"worktree": str(root), "branch": "refs/heads/master"}]
            row_clean = check_resources.worktrees_row(str(root), now=now, worktree_entries=entries)
            self.assertEqual(row_clean.flag(), "")
            self.assertEqual(row_clean.used, 0)

            _mk_tree_dir(root, "stale-one", now - 40 * 3600)
            row_stale = check_resources.worktrees_row(str(root), now=now, worktree_entries=entries)
            self.assertEqual(row_stale.flag(), "STALE")
            self.assertEqual(row_stale.used, 1)
            self.assertIn("stale-one", row_stale.note)


class HandoffSectionTreesTests(unittest.TestCase):
    def test_section_trees_tags_stale_and_lists_ghosts_without_git_calls(self):
        now = 1_800_000_000.0
        old = now - 50 * 3600
        fresh = now - 3600
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_maps(
                tmp,
                agents=[{"name": "ag1", "tree": "owned-tree"}],
                handoff_text="- Trees kept: `_seed`, `kept-tree`.\n",
            )
            _mk_tree_dir(root, "owned-tree", old)
            _mk_tree_dir(root, "kept-tree", old)
            _mk_tree_dir(root, "stale-live", old)
            _mk_tree_dir(root, "fresh-live", fresh)
            _mk_tree_dir(root, "orphan-dir", old)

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
            # Owned, kept, and fresh trees must not be tagged [STALE].
            for name in ("owned-tree", "kept-tree", "fresh-live"):
                line = next(l for l in out if f"  {name} " in l)
                self.assertNotIn("[STALE]", line)
            # Stale live tree and unregistered orphan folder must be tagged [STALE].
            stale_line = next(l for l in out if "  stale-live " in l)
            self.assertIn("[STALE]", stale_line)
            orphan_line = next(l for l in out if "  orphan-dir " in l)
            self.assertIn("(not a git worktree)", orphan_line)
            self.assertIn("[STALE]", orphan_line)
            # Prunable ghosts get one summary line and never invoke git -C on their missing path.
            self.assertIn("STALE prunable ghost git worktree entries (2): ghost-a, ghost-b", text)
            self.assertFalse(any("ghost-" in p for p in called_paths))


if __name__ == "__main__":
    unittest.main()
