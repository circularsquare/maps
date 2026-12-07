"""T-5720: requests.py dismiss and tasks.py close --declined set player-request groups to dismissed with her reason, and
sort-brief shows the reason, so a sorter files a repeat of a declined ask into that group.
    python -m unittest trainworld/tools/test_request_dismiss.py"""
import argparse
import importlib.util
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks  # noqa: E402
import testroot  # noqa: E402
from test_quiet import _make_root  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "tw_requests", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "board", "requests.py"))
requests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(requests)


def group(gid, task=None, state="open"):
    return {"id": gid, "title": gid, "reports": [gid + "-r"], "count": 1, "match": {"line": "trams", "task": task},
            "state": state, "decided_at": None}


class DismissTest(unittest.TestCase):
    def setUp(self):
        self.tw = testroot.make(self)
        self.r, _ = _make_root(str(self.tw.parent), [])
        self.path = self.tw / "notes" / "board-requests.json"
        self.path.write_text(json.dumps({"sorted_at": "x", "groups": [group("g1"), group("g2", "T-7"), group("g3")]}),
                             encoding="utf-8")

    def states(self):
        return {g["id"]: (g["state"], g.get("decided_why")) for g in json.loads(self.path.read_text(encoding="utf-8"))["groups"]}

    def test_dismiss_by_id_and_unknown_id_changes_nothing(self):
        with self.assertRaises(KeyError):
            requests.dismiss(self.path, "no", ids=["g1", "g9"])
        self.assertEqual(self.states()["g1"], ("open", None))
        self.assertEqual(requests.dismiss(self.path, "DECISIONS 2026-11-30 (T-4861)", ids=["g1", "g3"]), ["g1", "g3"])
        s = self.states()
        self.assertEqual(s["g1"], ("dismissed", "DECISIONS 2026-11-30 (T-4861)"))
        self.assertEqual(s["g2"], ("open", None))

    def test_sort_brief_shows_why(self):
        requests.dismiss(self.path, "Anita declined T-7: no", ids=["g1"])
        buf = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")   # sort_brief reconfigures stdout
        old = requests.GROUPS, requests.REPORTS, requests.INBOX
        requests.GROUPS, requests.REPORTS, requests.INBOX = self.path, self.tw / "notes" / "r.jsonl", self.tw / "notes" / "i.jsonl"
        try:
            with redirect_stdout(buf):
                requests.sort_brief()
        finally:
            requests.GROUPS, requests.REPORTS, requests.INBOX = old
        buf.seek(0)
        self.assertIn("g1 | dismissed | 1 | g1 | trams | Anita declined T-7: no", buf.read())

    def close(self, declined):
        (self.tw / "TASKS.md").write_text("# Tasks\n- T-7 [P3] {L:workflow} Trams at 0 on bridges\n", encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.finish(self.r, argparse.Namespace(id="T-7", reason="she said no", notes=None, declined=declined), "close")
        self.assertEqual(code, 0)
        return buf.getvalue()

    def test_close_declined_dismisses_matched_groups(self):
        out = self.close(True)
        self.assertIn("player requests: g2 dismissed", out)
        s = self.states()
        self.assertEqual(s["g2"], ("dismissed", "Anita declined T-7: she said no"))
        self.assertEqual(s["g1"], ("open", None))

    def test_plain_close_leaves_groups(self):
        out = self.close(False)
        self.assertNotIn("player requests", out)
        self.assertEqual(self.states()["g2"], ("open", None))


if __name__ == "__main__":
    unittest.main()
