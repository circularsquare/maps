"""The board judges live numbers against the last accepted measurement."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import fit_board as board  # noqa: E402


def number(value, lower=False):
    return dict(model=value, real=10, lower_bound=lower)


def record(value, state="live"):
    return dict(country="XX", state=state, packs={}, live={"trips": number(value)})


class FitBoard(unittest.TestCase):
    def test_inclusive_edges(self):
        for value in [6, 14]:
            self.assertFalse(board.off(number(value)))
        for value in [5.99, 14.01]:
            self.assertTrue(board.off(number(value)))

    def test_lower_bound(self):
        self.assertTrue(board.off(number(5, True)))
        self.assertFalse(board.off(number(15, True)))

    def test_only_new_misses_hold(self):
        rows = []
        board.update(rows, record(15))
        board.update(rows, record(16))
        self.assertFalse(board.reasons(rows[0]))
        board.update(rows, record(11))
        self.assertEqual(rows[0]["accepted"]["trips"], number(11))
        board.update(rows, record(15))
        board.update(rows, record(18))
        self.assertEqual(board.reasons(rows[0]), ["trips"])
        self.assertEqual(rows[0]["accepted"]["trips"], number(11))
        board.update(rows, record(9))
        self.assertFalse(board.reasons(rows[0]))
        self.assertEqual(rows[0]["accepted"]["trips"], number(9))

    def test_candidate_never_holds_and_yes_accepts_live(self):
        rows = []
        board.update(rows, record(10))
        board.update(rows, record(18, "candidate"))
        board.update(rows, record(5))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(board.measure_stale(root), {})
            board.save(root, rows)
            self.assertEqual(board.held(root), {"XX": ["trips"]})
            board.yes("XX", root)
            self.assertFalse(board.held(root))
            self.assertEqual(board.records(root)[0]["accepted"]["trips"], number(5))

    def test_unchanged_packs_skip_measurement(self):
        rows = []
        board.update(rows, record(10))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            board.save(root, rows)
            with patch.object(board, "geography", return_value=([],)), patch.object(board, "measure") as measure:
                self.assertFalse(board.measure_stale(root))
                measure.assert_not_called()

    def test_failed_refresh_holds_until_retried(self):
        rows = []
        board.update(rows, record(10))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            board.save(root, rows)
            with patch.object(board, "geography", side_effect=ValueError("changed packs")):
                self.assertIn("changed packs", board.measure_stale(root)["XX"][0])
            with self.assertRaisesRegex(ValueError, "changed packs"):
                board.yes("XX", root)
            with patch.object(board, "measure", return_value=record(11)):
                self.assertFalse(board.measure_stale(root))

