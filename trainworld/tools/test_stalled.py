"""tools/stalled.py: which of her asks show, and in what words.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_stalled.py
"""
import datetime
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testroot  # noqa: E402
from testroot import rebuildq  # noqa: E402
import stalled  # noqa: E402

NOW = datetime.datetime(2026, 12, 7, 12, 0)
TASKS = """# Tasks
- T-9001 [P1] {L:x} Lisbon rebuilt
  - Context: Your 12-07: rebuild Lisbon with the new ferries please
  - Goal: Lisbon ships
- T-9002 [P2] {L:x} Not hers
  - Context: Ring cuts shed a thin arm.
"""


def job(jid, task="T-9002", **kw):
    return {"id": jid, "task": task, "what": f"the {jid} job", "cmd": ["x"], "cores": 1, **kw}


class Stalled(unittest.TestCase):
    def setUp(self):
        self.root = testroot.make(self)
        (self.root / "TASKS.md").write_text(TASKS, encoding="utf-8")
        self.logs = rebuildq.LOGS
        self.logs.mkdir(parents=True)
        self.state = {"jobs": {}}

    def write(self, jobs):
        rebuildq.QUEUE.write_text(json.dumps({"world_cores": 6, "jobs": jobs}), encoding="utf-8")
        rebuildq.STATE_DIR.mkdir(parents=True, exist_ok=True)
        rebuildq.STATE.write_text(json.dumps(self.state), encoding="utf-8")

    def log(self, jid, stamp, body, rc):
        (self.logs / f"{jid}-{stamp}.log").write_text(f"{body}\n2026-12-01T00:00:00 exit {rc}\n", encoding="utf-8")

    def test_failed_ask_in_her_words_with_the_run_reason(self):
        es = job("es", asked={"on": "2026-11-28", "words": "Madrid and Barcelona again"})
        self.log("es", "20261130-032912", "\n".join([
            rebuildq.run_report.end_line("previous run"), "mad: PARKED: old error",
            rebuildq.run_report.end_line("not done: intercity failed"), rebuildq.run_report.fit_line([])]), 3)
        self.log("es-two", "20261201-000000", "another job's log", 1)
        self.state["jobs"]["es"] = {"status": "failed", "why": "exit 3", "ended": "2026-11-30T05:48:15"}
        self.write([es, job("es-after", after=["es"], asked=es["asked"])])
        [a] = stalled.items(NOW)
        self.assertEqual((a["on"], a["words"], a["waited_d"]), ("2026-11-28", "Madrid and Barcelona again", 9))
        [(what, why)] = a["jobs"]   # the job waiting behind its own ask's job is left out
        self.assertEqual(what, "the es job")
        self.assertIn("failed 1 of 1 tries since 11-30 03:29", why)
        self.assertIn("not done: intercity failed", why)

    def test_task_context_links_and_a_fresh_ask_waits_a_day(self):
        hold = dict(until=["T-9002"], why="waits for the ferry list")
        self.write([job("lis", task="T-9001", hold=hold), job("other", hold=hold)])
        self.assertEqual(stalled.items(NOW), [])
        [a] = stalled.items(NOW + datetime.timedelta(days=1))
        self.assertEqual(a["words"], "rebuild Lisbon with the new ferries please")
        self.assertEqual(a["jobs"], [("the lis job", "held: until T-9002: waits for the ferry list")])

    def test_waiting_behind_another_ask_names_it_and_done_drops(self):
        self.state["jobs"]["big"] = {"status": "failed", "why": "exit 1"}
        self.state["jobs"]["old"] = {"status": "done"}
        self.write([job("big"), job("mine", after=["big"], asked={"on": "2026-12-01", "words": "Oslo split"}),
                    job("old", asked={"on": "2026-11-01", "words": "done long ago"})])
        [a] = stalled.items(NOW)
        why = a["jobs"][0][1]
        self.assertIn('waiting behind "the big job", which is failed (exit 1)', why)
        self.assertIn("the queue runner is not running", why)

    def test_check_refuses_a_malformed_asked(self):
        self.write([job("a", asked={"on": "11-28", "words": "x"})])
        self.assertEqual(rebuildq.check(), 1)


if __name__ == "__main__":
    unittest.main()
