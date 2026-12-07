"""tools/stalled.py: which of her asks show, and in what words.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_stalled.py
"""
import datetime
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent

_root = tempfile.mkdtemp(prefix="stalled-test-")
os.environ["REBUILDQ_ROOT"] = _root
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import rebuildq  # noqa: E402
import stalled  # noqa: E402

NOW = datetime.datetime(2026, 12, 7, 12, 0)
TASKS = """# Tasks
- T-9001 [P1] {L:x} Lisbon rebuilt
  - Context: Your 12-07: rebuild Lisbon with the new ferries please
  - Goal: Lisbon ships
- T-9002 [P2] {L:x} Not hers
  - Context: Ring cuts shed a thin arm.
"""


def job(jid, task="T-1", **kw):
    return {"id": jid, "task": task, "what": f"the {jid} job", "cmd": ["x"], "cores": 1, **kw}


class Stalled(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_root, ignore_errors=True)
        (Path(_root) / "notes").mkdir(parents=True)
        (Path(_root) / "TASKS.md").write_text(TASKS, encoding="utf-8")
        self.logs = Path(_root) / "logs"
        self.logs.mkdir()
        rebuildq.LOGS = self.logs
        self.state = {"jobs": {}}

    def write(self, jobs):
        (Path(_root) / "notes" / "rebuildq.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        rebuildq.STATE_DIR.mkdir(parents=True, exist_ok=True)
        rebuildq.STATE.write_text(json.dumps(self.state), encoding="utf-8")

    def log(self, jid, stamp, body, rc):
        (self.logs / f"{jid}-{stamp}.log").write_text(f"{body}\n2026-12-01T00:00:00 exit {rc}\n", encoding="utf-8")

    def test_failed_ask_in_her_words_with_the_parked_reason(self):
        es = job("es", asked={"on": "2026-11-28", "words": "Madrid and Barcelona again"})
        self.log("es", "20261130-032912", "batch\n  mad: PARKED: joint group val (val sev mal mea alc cat mur cad grn cod): intercity failed", 3)
        self.log("es-two", "20261201-000000", "another job's log", 1)
        self.state["jobs"]["es"] = {"status": "failed", "why": "exit 3", "ended": "2026-11-30T05:48:15"}
        self.write([es, job("es-after", after=["es"], asked=es["asked"])])
        [a] = stalled.items(NOW)
        self.assertEqual((a["on"], a["words"], a["waited_d"]), ("2026-11-28", "Madrid and Barcelona again", 9))
        [(what, why)] = a["jobs"]   # the job waiting behind its own ask's job is left out
        self.assertEqual(what, "the es job")
        self.assertIn("failed 1 of 1 tries since 11-30 03:29", why)
        self.assertIn("mad parked: joint group val (...): intercity failed", why)

    def test_task_context_links_and_a_fresh_ask_waits_a_day(self):
        self.write([job("lis", task="T-9001", hold="waits for the ferry list"), job("other", task="T-9002", hold="x")])
        self.assertEqual(stalled.items(NOW), [])
        [a] = stalled.items(NOW + datetime.timedelta(days=1))
        self.assertEqual(a["words"], "rebuild Lisbon with the new ferries please")
        self.assertEqual(a["jobs"], [("the lis job", "held: waits for the ferry list")])

    def test_waiting_behind_another_ask_names_it_and_done_drops(self):
        self.state["jobs"]["big"] = {"status": "failed", "why": "exit 1"}
        self.state["jobs"]["old"] = {"status": "done"}
        self.write([job("big"), job("mine", after=["big"], asked={"on": "2026-12-01", "words": "Oslo split"}),
                    job("old", asked={"on": "2026-11-01", "words": "done long ago"})])
        [a] = stalled.items(NOW)
        why = a["jobs"][0][1]
        self.assertIn('waiting behind "the big job", which is failed (exit 1)', why)
        self.assertIn("the queue runner is not running", why)

    def test_watch_prints_an_ask_once(self):
        self.state["jobs"]["es"] = {"status": "failed", "why": "exit 1"}
        self.write([job("es", asked={"on": "2026-12-06", "words": "Spain please"})])
        told = set()
        stalled.items.__defaults__ = (NOW,)
        try:
            [line] = stalled.watch_lines(told)
            self.assertTrue(line.startswith('stalled: her 12-06 (1 d ago): "Spain please"; failed: exit 1'))
            self.assertEqual(stalled.watch_lines(told), [])
            self.state["jobs"]["es"] = {"status": "done"}
            self.write([job("es", asked={"on": "2026-12-06", "words": "Spain please"})])
            self.assertEqual(stalled.watch_lines(told), [])
            self.assertEqual(told, set())
        finally:
            stalled.items.__defaults__ = (None,)

    def test_check_refuses_a_malformed_asked(self):
        self.write([job("a", asked={"on": "11-28", "words": "x"})])
        self.assertEqual(rebuildq.check(), 1)


if __name__ == "__main__":
    unittest.main()
