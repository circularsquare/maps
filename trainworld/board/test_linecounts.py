import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import linecounts as lc  # noqa: E402

class TrackAndGross(unittest.TestCase):
    def test_gross_counts_only_counted_source(self):
        out = "\n".join(["10\t2\ttrainworld/sim/src/track/a.rs", "5\t5\ttrainworld/sim/src/track/tests.rs",
                         "7\t1\ttrainworld/docs/x.md", "-\t-\ttrainworld/app/public/a.png", "3\t0\ttrainworld/tools/t.py"])
        with mock.patch.object(lc, "git", return_value=out):
            self.assertEqual(lc.gross("aaa", "bbb"), {"lines": {"added": 13, "removed": 2}})

    def test_count_splits_track_and_keeps_board_in_tools(self):
        out = "\n".join(["HEAD:trainworld/sim/src/track/net/a.rs:100", "HEAD:trainworld/sim/src/track/net/b.rs:20",
                         "HEAD:trainworld/sim/src/track/mod.rs:7", "HEAD:trainworld/sim/src/track/tests.rs:999",
                         "HEAD:trainworld/board/build.py:50", "HEAD:trainworld/board/test_linecounts.py:9",
                         "HEAD:trainworld/tools/tasks.py:5"])
        with mock.patch.object(lc, "git", return_value=out):
            got = lc.count("HEAD")
        self.assertEqual(got["track"], {"net": 120, "mod": 7})
        self.assertEqual(got["sec"]["sim/track"], 127)
        self.assertEqual(got["sec"]["tools"], 55)
        self.assertEqual(got["test"], 1008)

    def test_backfill_gross_recounts_old_rows_and_adds_gross_after_the_first(self):
        rows_in = [{"t": "2026-12-01T00:00Z", "c": "aaa", "sec": {}, "test": 0},
                   {"t": "2026-12-02T00:00Z", "c": "bbb", "sec": {}, "test": 0, "track": {"net": 1}}]
        g = {"lines": {"added": 40, "removed": 90}}
        with tempfile.TemporaryDirectory() as d:
            rows, out = Path(d) / "r.jsonl", Path(d) / "o.json"
            rows.write_text("".join(json.dumps(r) + "\n" for r in rows_in), encoding="utf-8")
            with mock.patch.object(lc, "ROWS", rows), mock.patch.object(lc, "OUT", out), \
                    mock.patch.object(lc, "count", return_value={"sec": {"tools": 3}, "test": 1, "track": {"net": 2}}) as cnt, \
                    mock.patch.object(lc, "gross", return_value=g) as gr:
                self.assertEqual(lc.backfill_gross(), 2)
                cnt.assert_called_once_with("aaa")
                gr.assert_called_once_with("aaa", "bbb")
                self.assertEqual(lc.backfill_gross(), 0)
            got = [json.loads(line) for line in rows.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(got[0]["track"], {"net": 2})
        self.assertNotIn("gross", got[0])
        self.assertEqual(got[1]["gross"], g)
        self.assertEqual(got[1]["track"], {"net": 1})


if __name__ == "__main__":
    unittest.main()
