"""T-8079: handoff.py's line on how long Rust test builds took and waited for cores.
    python -m unittest trainworld/tools/test_handoff_builds.py"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handoff  # noqa: E402

NOW = 1_800_000_000


def build(hours_ago, minutes, base=None, wait=None):
    run = {"t": NOW - hours_ago * 3600, "compile_s": minutes * 60}
    return {**run, **({"base": base} if base else {}), **({"wait_s": wait * 60} if wait is not None else {})}


class BuildsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.maps = Path(tmp.name)

    def lines(self, main=(), *trees, wake=False):
        """What the section prints for the main tree's log and the trees', each a list of runs or raw lines."""
        places = [self.maps] + [self.maps / ".tw-trees" / f"t{i}" for i in range(len(trees))]
        for place, log in zip(places, (main, *trees)):
            target = place / "trainworld" / "sim" / "target"
            target.mkdir(parents=True, exist_ok=True)
            (target / "agent-cargo-runs.jsonl").write_bytes(
                b"".join((r if isinstance(r, bytes) else json.dumps(r).encode()) + b"\n" for r in log))
        out = []
        with mock.patch.object(handoff, "tree_paths", return_value=[str(p) for p in places[1:]]):
            handoff.section_build_times(str(self.maps), out, NOW, slow_only=wake)
        return out

    def test_medians_of_the_three_kinds_and_the_wait(self):
        main = [build(9, 30, "a", 50), build(5, 6, "b", 1), build(4, 2, "b", 2), build(3, 0.05, "c", 60), build(2, 3, "b", 3)]
        tree = [build(5, 8, "a", 4), build(4, 7, "b", 5), {"t": NOW - 3600, "refused": True, "wait_s": 0.0}, build(1, 4, "b", 6)]
        self.assertEqual(self.lines(main, tree, []), [
            "builds, last 6 hours: first 8.0 min (1), after a rebase 6.5 min (2), later 3.0 min (3); wait for cores 3.5 min"])

    def test_nothing_built(self):
        self.assertEqual(self.lines([build(7, 5, "a", 1), build(1, 0.05, "a", 1)]), ["builds, last 6 hours: none"])

    def test_a_build_that_cannot_be_compared_is_later_and_counted(self):
        self.assertEqual(self.lines([build(5, 9), build(4, 2), build(3, 3, "a", 1), build(2, 7, "b", 1)]), [
            "builds, last 6 hours: first 9.0 min (1), after a rebase 7.0 min (1), later 2.5 min (2); wait for cores 1.0 min (2 without a base)"])

    def test_slow_later_builds_are_flagged_and_reach_a_wake(self):
        def later(n, minutes):
            return [build(5, 1, "a")] + [build(4, minutes, "a")] * n

        self.assertEqual(self.lines(later(5, 4.1), wake=True), ["SLOW BUILDS: builds, last 6 hours: first 1.0 min (1), later 4.1 min (5)"])
        for n, minutes in ((5, 4), (4, 9)):
            with self.subTest(n=n, minutes=minutes):
                self.assertEqual(self.lines(later(n, minutes), wake=True), [])
                self.assertTrue(self.lines(later(n, minutes))[0].startswith("builds, "))

    def test_a_line_that_cannot_be_read_is_skipped(self):
        bad = [b'{"t": 17999', b"\xff\xfe", b"[]", {"t": "now", "compile_s": 600}, {"t": NOW, "compile_s": None}]
        self.assertEqual(self.lines([build(2, 5, "a"), *bad, build(1, 3, "a")]), [
            "builds, last 6 hours: first 5.0 min (1), later 3.0 min (1)"])


if __name__ == "__main__":
    unittest.main()
