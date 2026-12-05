import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import linecounts as lc  # noqa: E402

TOTALS = {"dec": {"sim/track": 5}, "cases": {"sim/track": 2}}


class BranchTotals(unittest.TestCase):
    def test_row_at_carries_dec_and_cases(self):
        with mock.patch.object(lc, "git", return_value="2026-12-01T10:00:00+00:00"), \
                mock.patch.object(lc, "count", return_value={"sec": {"sim/track": 1}, "test": 0}), \
                mock.patch.object(lc, "branch_totals", return_value=TOTALS):
            row = lc.row_at("abcdef1234567")
        self.assertEqual(row["dec"], TOTALS["dec"])
        self.assertEqual(row["cases"], TOTALS["cases"])
        self.assertEqual(row["c"], "abcdef123")

    def test_backfill_branches_fills_only_old_rows(self):
        old = {"t": "2026-11-01T00:00Z", "c": "aaa", "sec": {}, "test": 0}
        new = {"t": "2026-11-02T00:00Z", "c": "bbb", "sec": {}, "test": 0, "dec": {"x": 9}, "cases": {"x": 1}}
        with tempfile.TemporaryDirectory() as d:
            rows, out = Path(d) / "r.jsonl", Path(d) / "o.json"
            rows.write_text("".join(json.dumps(r) + "\n" for r in (old, new)), encoding="utf-8")
            with mock.patch.object(lc, "ROWS", rows), mock.patch.object(lc, "OUT", out), \
                    mock.patch.object(lc, "OVERRIDES", Path(d) / "none"), \
                    mock.patch.object(lc, "branch_totals", return_value=TOTALS) as bt:
                self.assertEqual(lc.backfill_branches(), 1)
                bt.assert_called_once_with("aaa")
                self.assertEqual(lc.backfill_branches(), 0)
            got = [json.loads(line) for line in rows.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(got[0]["dec"], TOTALS["dec"])
            self.assertEqual(got[1]["dec"], {"x": 9})
            self.assertEqual(len(json.loads(out.read_text(encoding="utf-8"))["rows"]), 2)


if __name__ == "__main__":
    unittest.main()
