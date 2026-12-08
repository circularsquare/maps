"""Unit tests for reports.py's 30-line show and Ask Anita lift (T-5502).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_reports_asks.py
"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import asks  # noqa: E402
import reports  # noqa: E402

REPORT = "\n".join([f"line {i}" for i in range(1, 41)] + ["Ask Anita: keep the old fare table for ferries?",
                                                          "Detail in notes/T-7-extra.md"])


class Out(io.StringIO):
    def reconfigure(self, **_):   # main() sets utf-8 on the real stdout
        pass


class AnitaAsks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "notes").mkdir()
        (self.root / "notes" / "T-7.md").write_text("# T-7\n- Ask Anita whether the ferry tool stays.\n", encoding="utf-8")
        (self.root / "notes" / "T-7-extra.md").write_text("ask anita: colour of the new button\nnothing\n", encoding="utf-8")
        self.rec = reports.Box(str(self.root)).add("fix-a", REPORT, task="T-7")

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, *args):
        buf = Out()
        with redirect_stdout(buf), mock.patch.object(sys, "argv", ["reports.py", "--root", str(self.root), *args]):
            code = reports.main()
        return code, buf.getvalue()

    def test_finds_report_and_linked_note_lines(self):
        found = reports.anita_asks(str(self.root), self.rec)
        self.assertEqual([w for w, _ in found], ["report", "notes/T-7-extra.md", "notes/T-7.md"])

    def test_show_prints_30_lines_and_the_asks(self):
        self.assertEqual(reports.SHOW_LINES, 30)
        code, out = self.cli("show", "T-7")
        self.assertEqual(code, 0)
        self.assertIn("line 30\n", out)
        self.assertNotIn("line 31\n", out)
        self.assertIn("12 more lines cut", out)
        self.assertEqual(out.count("ASK ANITA ("), 3)

    def test_list_is_loud(self):
        _, out = self.cli("list")
        self.assertIn("ASK ANITA (report): Ask Anita: keep the old fare table", out)
        self.assertIn("3 ASK ANITA line(s) above", out)

    def test_file_asks_once(self):
        self.assertEqual(self.cli("show", "T-7", "--file-asks")[0], 2)
        _, out = self.cli("show", "T-7", "--file-asks", "--by", "orch")
        self.assertIn("filed a-", out)
        asks = json.loads((self.root / "notes" / "asks.json").read_text(encoding="utf-8"))
        self.assertEqual(len(asks), 3)
        self.assertEqual(asks[0]["title"], "keep the old fare table for ferries?")
        self.assertIn(self.rec["id"], asks[0]["text"])
        _, out = self.cli("show", "T-7", "--file-asks", "--by", "orch")
        self.assertIn("no new asks to file", out)

    def test_add_refuses_a_repeat_and_shows_her_answer(self):
        s = asks.Store(str(self.root))
        add = lambda title, new=False: asks.cmd_add(s, SimpleNamespace(title=title, text="?", by="o", new=new))
        with redirect_stdout(Out()) as buf:
            add("Retry limit for agents")
            asks.cmd_answer(s, SimpleNamespace(id=s.logged()[-1]["id"], note="keep 3", by=""))
            self.assertEqual(add("the retry-limit counter"), 1)
            self.assertEqual(add("a new tram colour"), 0)
            self.assertEqual(add("retry-limit counter again", new=True), 0)
        self.assertIn("Retry limit for agents: keep 3\ndifferent question? rerun with --new", buf.getvalue())
        self.assertEqual(len(s.asks()), 2)


if __name__ == "__main__":
    unittest.main()
