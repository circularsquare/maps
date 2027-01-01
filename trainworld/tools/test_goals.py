"""Goal status comes from her answer to the current wording, coverage from open work."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import testroot  # noqa: E402
import asks  # noqa: E402
import goals  # noqa: E402
import build  # noqa: E402


class Goals(unittest.TestCase):
    def setUp(self):
        self.tw = testroot.make(self)
        self.path = self.tw / "GOALS.md"
        self.path.write_text("## Track\n5. Stay put.\n## Lines\n2. No gaps.\n", encoding="utf-8")

    def test_initial_and_number(self):
        self.assertEqual(goals.read_goals(self.tw), {"T5": ("Track", "Stay put."), "L2": ("Lines", "No gaps.")})
        self.path.write_text("## Track\n## Trains\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            goals.read_goals(self.tw)

    def test_confirmation_only_covers_same_sentence_and_id(self):
        store = asks.Store(self.tw)
        store.save([{"id": "a-1", "title": "T5 and L2 achieved?"}])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(asks.cmd_answer(store, SimpleNamespace(id="a-1", yes="T5,L2", note="yes", by="")), 0)
        self.assertEqual(goals.achieved(self.tw)["T5"]["note"], "yes")
        self.path.write_text("## Track\n5. New words.\n## Lines\n3. No gaps.\n", encoding="utf-8")
        self.assertEqual(goals.achieved(self.tw), {})

    def test_coverage_counts_every_priority_and_does_not_block_board(self):
        text = "- T-7 [P1] {L:rails} {goal:T5} Fix\n- T-8 [P4] {L:rails} {goal:L2} Later\n"
        (self.tw / "TASKS.md").write_text(text, encoding="utf-8")
        self.assertEqual(goals.serving(self.tw), {"T5": ["T-7"], "L2": ["T-8"]})
        card = build.parse_tasks(text)[0]
        self.assertEqual((card["text"], card["after"]), ("Fix", []))
        with redirect_stdout(io.StringIO()) as out:
            goals.list_goals(self.tw)
        self.assertIn("L2: No gaps. — T-8", out.getvalue())
