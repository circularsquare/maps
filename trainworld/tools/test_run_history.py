"""Unit tests for tools/run_history.py, tasks.py launch's retry circuit-breaker and handoff.py tree health (T-5502).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_run_history.py
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import agent_tokens  # noqa: E402
import handoff  # noqa: E402
import run_history  # noqa: E402
import tasks  # noqa: E402

TASKS_MD = "# Tasks\n\n- T-1 [P2] {L:x} First task. Open.\n- T-2 [P2] {L:x} Second task. Open.\n"
LOCAL = "%Y-%m-%d %H:%M:%S"


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.maps = Path(self.tmp.name)
        self.root = self.maps / "trainworld"
        (self.root / "notes").mkdir(parents=True)
        (self.root / "TASKS.md").write_text(TASKS_MD, encoding="utf-8")
        (self.root / "notes" / "board-live.json").write_text(json.dumps({"agents": [], "upnext": []}), encoding="utf-8")
        self.r = tasks.Root(str(self.root))

    def tearDown(self):
        self.tmp.cleanup()

    def runner(self, kind, name, task, tree, minutes, status="done", launch=False, readonly=None, pid=None, born=None):
        d = self.maps / "artifacts" / "trainworld" / kind / "agents" / f"{name}-{time.time_ns()}"
        d.mkdir(parents=True)
        t0 = time.time() - minutes * 60 - 60
        st = {"name": name, "task": task, "tree": tree, "status": status, "started": time.strftime(LOCAL, time.localtime(t0))}
        if pid is not None:
            st["pid"] = pid
        if born is not None:
            st["born"] = born
        if status != "running":
            st["ended"] = time.strftime(LOCAL, time.localtime(t0 + minutes * 60))
        (d / "state.json").write_text(json.dumps(st), encoding="utf-8")
        if launch:
            row = {"t": datetime.fromtimestamp(t0 - 5, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "name": name, "tasks": [task] if task else [], "tree": tree or name}
            if readonly:
                row["readonly"] = readonly
            run_history.append(str(self.root / run_history.LAUNCHES), row)

    def tokens(self, task, name, minutes):
        with open(self.root / "notes" / "agent-tokens.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"task": task, "name": name, "minutes": minutes}) + "\n")


class History(Fixture):
    def test_sums_runner_and_token_runs_by_task_or_tree(self):
        self.runner("claude", "fix-a", "T-1", "fix-a", 30)
        self.runner("gemini", "other", None, "fix-a", 15)               # same tree, no task
        self.runner("gemini", "other-task", "T-9", "fix-a", 15)         # same tree, other task: excluded
        self.tokens("T-1", "fix-a2: second pass", 45)
        self.tokens("T-2", "unrelated: x", 600)
        h = run_history.history(str(self.root), ["T-1"], "fix-a")
        self.assertEqual(h["runs"], 3)
        self.assertAlmostEqual(h["hours"], 1.5, delta=0.05)
        self.assertEqual(run_history.history(str(self.root), [], "nothing")["runs"], 0)

    def test_running_run_counts_to_now_and_launches_count_before_finish(self):
        self.runner("claude", "slow", "T-2", "slow", 90, status="running")
        h = run_history.history(str(self.root), ["T-2"], None)
        self.assertEqual(h["runs"], 1)
        self.assertGreaterEqual(h["hours"], 1.5)
        for _ in range(3):
            run_history.record_launch(str(self.root), "slow", ["T-2"], "slow")
        self.assertEqual(run_history.history(str(self.root), ["T-2"], None)["runs"], 3)

    def test_stopped_runs_and_their_launches_are_excluded(self):
        self.runner("claude", "fix-a", "T-1", "fix-a", 60, status="stopped", launch=True)
        self.runner("gemini", "fix-a", "T-1", "fix-a", 45, status="stopped", launch=True)
        self.runner("claude", "fix-a", "T-1", "fix-a", 30, status="done", launch=True)
        self.runner("gemini", "fix-a", "T-1", "fix-a", 15, status="failed", launch=False)
        self.runner("claude", "fix-a", "T-1", "fix-a", 15, status="timeout", launch=False)
        h = run_history.history(str(self.root), ["T-1"], "fix-a")
        self.assertEqual(h["runs"], 3)
        self.assertEqual(h["launches"], 1)
        self.assertEqual(h["all_launches"], 3)
        self.assertIsNotNone(h["first_launch"])
        self.assertAlmostEqual(h["hours"], 1.0, delta=0.05)

    def test_review_launch_excludes_runner_state_json(self):
        # state.json says nothing about the kind; the launch row does.
        self.runner("gemini", "fix-a", "T-1", "fix-a", 30, status="done", launch=True, readonly="review")
        self.runner("claude", "fix-a", "T-1", "fix-a", 15, status="done", launch=True)
        h = run_history.history(str(self.root), ["T-1"], "fix-a")
        self.assertEqual(h["runs"], 1)
        self.assertEqual(h["launches"], 1)
        self.assertEqual(h["all_launches"], 1)
        self.assertIsNotNone(h["first_launch"])
        self.assertAlmostEqual(h["hours"], 0.25, delta=0.05)

    def test_in_session_run_takes_its_launch_rows_kind(self):
        def agent(name, launched, start, readonly=None):
            row = {"t": f"2026-12-07T{launched}Z", "name": name, "tasks": ["T-1"], "tree": name}
            if readonly:
                row.update(readonly)
            run_history.append(str(self.root / run_history.LAUNCHES), row)
            run_history.append(str(self.root / "notes" / "agent-tokens.jsonl"), {
                "task": "T-1", "name": f"{name}: x", "minutes": 30,
                "start": f"2026-12-07T{start}Z", "at": f"2026-12-07T{start[:3]}59:00Z"})

        agent("bus", "03:00:00", "03:00:30", {"readonly": "design"})
        agent("old", "04:00:00", "04:00:30", {"review": True})                   # a row from before `readonly`
        h = run_history.history(str(self.root), ["T-1"])
        self.assertEqual((h["runs"], h["hours"], h["readonly"]), (0, 0.0, {"design": 1, "review": 1}))
        # a build under the design's own name, within the hour, still counts
        agent("bus", "03:40:00", "03:40:30")
        h = run_history.history(str(self.root), ["T-1"])
        self.assertEqual((h["runs"], h["hours"]), (1, 0.5))


    def test_review_run_under_another_name_is_not_counted(self):
        def launch(name, t, **kw):
            run_history.append(str(self.root / run_history.LAUNCHES),
                               {"t": f"2026-12-07T{t}Z", "name": name, "tasks": ["T-1"], "tree": name, **kw})

        def token(name, start):
            run_history.append(str(self.root / "notes" / "agent-tokens.jsonl"), {
                "task": "T-1", "name": name, "minutes": 6, "start": f"2026-12-07T{start}Z", "at": f"2026-12-07T{start}Z"})

        # T-5490's case: the token row is named from the agent's description
        launch("helpers-diagnosis", "01:41:01", readonly="review")
        token("T-1 run-3 diagnosis (read-only)", "01:41:16")
        h = run_history.history(str(self.root), ["T-1"])
        self.assertEqual((h["runs"], h["hours"]), (0, 0.0))
        # the review's launch excuses one run only, and none that starts long after it
        token("second agent", "01:42:00")
        token("later agent", "03:00:00")
        self.assertEqual(run_history.history(str(self.root), ["T-1"])["runs"], 2)
        # nearer to a build launch than to a review's: the build's
        launch("rev", "05:00:00", readonly="review")
        launch("build", "05:01:00")
        token("reading it over", "05:00:10")
        token("fixing it", "05:01:10")
        h = run_history.history(str(self.root), ["T-1"])
        self.assertEqual((h["runs"], h["hours"]), (3, 0.3))


class OnlyChangesAreTries(Fixture):
    def test_a_run_counts_only_if_it_changed_source(self):
        def launch(name, t):
            run_history.append(str(self.root / run_history.LAUNCHES),
                               {"t": f"2026-12-07T{t}Z", "name": name, "tasks": ["T-1"], "tree": name})

        def token(name, start, **kw):
            run_history.append(str(self.root / "notes" / "agent-tokens.jsonl"), {
                "task": "T-1", "name": name, "minutes": 60, "start": f"2026-12-07T{start}Z",
                "at": f"2026-12-07T{start}Z", **kw})

        def counted():
            h = run_history.history(str(self.root), ["T-1"])
            return h["runs"], h["launches"], h["hours"]

        launch("plan", "01:00:00")                              # unflagged, and wrote only notes
        token("reading the code", "01:00:20", changed=[])
        token("a helper with no launch", "02:00:00", changed=[])
        self.assertEqual(counted(), (0, 0, 0.0))
        launch("fix", "03:00:00")
        token("fix: one line", "03:00:20", changed=["trainworld/tools/a.py"])
        token("from before the field", "04:00:00")
        self.assertEqual(counted(), (2, 1, 2.0))

    def test_in_session_record_lists_only_writes_that_went_through(self):
        def use(i, name, path):
            return {"message": {"content": [{"type": "tool_use", "id": i, "name": name, "input": {"file_path": path}}]}}

        refused = {"message": {"content": [{"type": "tool_result", "tool_use_id": "2", "is_error": True}]}}
        es = [use("1", "Edit", "a"), use("2", "Write", "b"), refused, use("3", "Read", "c"), {"message": {"content": "hi"}}]
        self.assertEqual(agent_tokens.written_paths(es), ["a"])

    def test_what_is_source(self):
        maps = str(self.maps).replace("\\", "/")
        paths = [f"{maps}/.tw-trees/x/trainworld/sim/a.rs", f"{maps}/trainworld/docs/b.md",
                 f"{maps}/trainworld/notes/T-1.md", f"{maps}/.tw-trees/x/trainworld/notes/T-1/c.py",
                 f"{maps}/trainworld/TASKS.md", f"{maps}/artifacts/trainworld/scratch/x/d.py", "Z:/elsewhere/e.py"]
        self.assertEqual(run_history.edited_sources(str(self.root), paths),
                         ["trainworld/docs/b.md", "trainworld/sim/a.rs"])

    def test_tree_snapshot_sees_only_what_changed_after_it(self):
        repo = self.maps / "tree"
        (repo / "trainworld" / "notes").mkdir(parents=True)
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
        (repo / "trainworld" / "a.py").write_text("earlier run\n", encoding="utf-8")
        before = run_history.tree_snapshot(repo)
        (repo / "trainworld" / "notes" / "T-1.md").write_text("plan\n", encoding="utf-8")
        self.assertEqual(run_history.changed_since(repo, before), [])
        (repo / "trainworld" / "a.py").write_text("this run\n", encoding="utf-8")
        self.assertEqual(run_history.changed_since(repo, before), ["trainworld/a.py"])


class Backfill(Fixture):
    def test_old_runner_records_are_filled_from_evidence_and_unknown_ones_stay_counted(self):
        maps = str(self.maps).replace("\\", "/")

        def old(name, steps=None, report=None):
            self.runner("gemini", name, "T-1", name, 30)
            d = next((self.maps / "artifacts" / "trainworld" / "gemini" / "agents").glob(name + "-*"))
            if steps is not None:
                (d / "steps.txt").write_text(steps, encoding="utf-8")
            if report is not None:
                (d / "report.md").write_text(report, encoding="utf-8")
            return d

        wrote = old("wrote", f"DONE edit_file {maps}/.tw-trees/wrote/trainworld/sim/a.rs \n", "No code was changed.")
        planned = old("planned", f"DONE write_file {maps}/.tw-trees/planned/trainworld/notes/T-1.md \n"
                                 f"ERROR edit_file {maps}/.tw-trees/planned/trainworld/sim/a.rs refused\n")
        said = old("said", report="Survey done. No code files were modified.")
        silent = old("silent", report="No sim or test files were edited.")
        landed = old("landed")
        run_history.append(str(self.root / run_history.LANDINGS),
                           {"t": "2099-01-01T00:00:00Z", "tree": "landed", "tasks": [], "commit": "abc"})
        real, agent_tokens.committed_sources = agent_tokens.committed_sources, lambda root, commit: []
        self.addCleanup(setattr, agent_tokens, "committed_sources", real)

        state = lambda d: json.loads((d / "state.json").read_text(encoding="utf-8"))  # noqa: E731
        _, filled, unknown = agent_tokens.backfill(str(self.root), dry=True)
        self.assertEqual((len(filled), len(unknown)), (4, 1))
        self.assertNotIn("changed", state(planned))
        agent_tokens.backfill(str(self.root))
        got = {n: (state(d).get("changed"), state(d).get("changed_from"))
               for n, d in (("wrote", wrote), ("planned", planned), ("said", said), ("silent", silent), ("landed", landed))}
        self.assertEqual(got, {"wrote": (["trainworld/sim/a.rs"], "transcript"), "planned": ([], "transcript"),
                               "said": ([], "report"), "silent": (None, None), "landed": ([], "landing abc")})
        self.assertEqual(run_history.history(str(self.root), ["T-1"])["runs"], 2)
        self.assertEqual(agent_tokens.backfill(str(self.root))[1], [])                 # rerunning fills nothing twice


class AgentCap(Fixture):
    def test_a_launch_past_the_max_needs_her_words(self):
        full = [{"name": f"a{i}", "tree": f"t{i}"} for i in range(tasks.MAX_AGENTS)]
        self.r.save_board({"agents": full, "upnext": []})

        def launch(name, her_ok=None):
            with redirect_stdout(io.StringIO()):
                return tasks.cmd_launch(self.r, SimpleNamespace(names=[name], task=None, tree=None, model=None,
                                                                diagnosis=None, no_task="test", her_ok=her_ok))
        self.assertEqual(launch("one-more"), 2)
        self.assertEqual(len(self.r.board()["agents"]), tasks.MAX_AGENTS)
        self.assertEqual(launch("a0"), 0)   # already on the board
        self.assertEqual(launch("one-more", her_ok="yes, an eighth"), 0)


class RetryGate(Fixture):
    def launch(self, diagnosis=None, task="T-1", name="fix-a", anita_ok=None):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.cmd_launch(self.r, SimpleNamespace(names=[name], task=task, tree=None, model=None,
                                                            diagnosis=diagnosis, anita_ok=anita_ok))
        return code, buf.getvalue()

    def test_first_two_launches_pass_and_are_logged(self):
        self.assertEqual(self.launch()[0], 0)
        self.r.save_board({"agents": [], "upnext": []})
        self.assertEqual(self.launch()[0], 0)
        rows = run_history.jsonl(str(self.root / run_history.LAUNCHES))
        self.assertEqual([r["tasks"] for r in rows], [["T-1"], ["T-1"]])

    def test_refused_claim_does_not_consume_a_run(self):
        self.assertEqual(self.launch(name="owner")[0], 0)
        for _ in range(2):
            self.assertEqual(self.launch(task="T-2,T-1")[0], 1)
        self.assertEqual(run_history.history(str(self.root), ["T-1"], "fix-a")["runs"], 1)
        self.assertEqual([a["name"] for a in self.r.board()["agents"]], ["owner"])
        self.assertEqual(self.launch(task="T-2", name="other")[0], 0)

    def test_third_launch_refused_without_diagnosis(self):
        self.tokens("T-1", "fix-a: one", 20)
        self.tokens("T-1", "fix-a: two", 20)
        code, out = self.launch()
        self.assertEqual(code, 2)
        self.assertIn("Not launched", out)
        self.assertNotIn("taking", (self.root / "TASKS.md").read_text(encoding="utf-8"))
        code, out = self.launch(diagnosis="too short")
        self.assertEqual(code, 2)

    def test_diagnosis_past_the_limit_notifies_anita(self):
        self.tokens("T-1", "fix-a: one", 20)
        self.tokens("T-1", "fix-a: two", 20)
        self.assertEqual(self.launch()[0], 2)
        why = "runs 1-2 timed out in the solver; root cause is the O(n^2) join; brief now scopes the join only"
        code, out = self.launch(diagnosis=why)
        self.assertEqual(code, 0)
        self.assertIn("RECONSIDER WORKFLOW + NOTIFY ANITA:", out)
        self.assertIn("taking", (self.root / "TASKS.md").read_text(encoding="utf-8"))
        self.assertEqual(run_history.jsonl(str(self.root / run_history.LAUNCHES))[-1]["diagnosis"], why)

    def test_bench_only_leaves_task_available_for_fix(self):
        self.r.save_board({"agents": [], "upnext": ["T-1"]})
        args = SimpleNamespace(names=["speed"], task="T-1", tree="bench", model=None, diagnosis=None,
                               bench_only="Measure NYC edit time")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(tasks.cmd_launch(self.r, args), 0)
        board = self.r.board()
        self.assertEqual(board["agents"][0]["task"], "")
        self.assertEqual(board["upnext"], ["T-1"])
        self.assertEqual((self.root / "TASKS.md").read_text(encoding="utf-8"), TASKS_MD)
        self.assertEqual(run_history.jsonl(str(self.root / run_history.LAUNCHES))[0]["tasks"], ["T-1"])
        self.assertEqual(self.launch()[0], 0)

    def test_bench_only_at_hard_limit_claims_nothing_and_adds_no_try(self):
        for i in range(tasks.HARD_RETRY_RUNS):
            self.tokens("T-1", f"fix-a: attempt {i}", 10)
        args = SimpleNamespace(names=["speed"], task="T-1", tree="fix-a", model=None, diagnosis=None,
                               bench_only="  Measure   NYC edit time  ")
        with redirect_stdout(io.StringIO()), mock.patch.object(tasks, "overlap_refusal") as overlap:
            self.assertEqual(tasks.cmd_launch(self.r, args), 0)
            overlap.assert_not_called()
        row, = run_history.jsonl(str(self.root / run_history.LAUNCHES))
        self.assertEqual(row["bench_only"], "Measure NYC edit time")
        self.assertEqual(row["readonly"], "bench")
        agent, = self.r.board()["agents"]
        self.assertEqual(agent["readonly"], "bench")
        self.assertNotIn("files", agent)
        run_history.append(self.root / "notes" / "agent-tokens.jsonl",
                           {"name": "speed", "task": "T-1", "start": row["t"], "minutes": 15})
        h = run_history.history(str(self.root), ["T-1"], "fix-a")
        self.assertEqual((h["runs"], h["launches"]), (tasks.HARD_RETRY_RUNS, 0))
        self.assertEqual(self.launch(diagnosis=self.WHY)[0], 2)

    def test_bench_only_requires_a_reason_and_ignores_file_claims(self):
        args = SimpleNamespace(names=["speed"], task="T-1", tree="fix-a", model=None, diagnosis=None,
                               bench_only="   ", files="tools/edit_bench.mjs#*")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(tasks.cmd_launch(self.r, args), 2)
            args.bench_only = "Measure NYC edit time"
            self.assertEqual(tasks.cmd_launch(self.r, args), 0)
        self.assertNotIn("files", self.r.board()["agents"][0])
        self.assertEqual(run_history.history(str(self.root), [], "fix-a")["runs"], 0)

    def test_review_launch_needs_no_diagnosis_and_is_not_counted(self):
        self.tokens("T-1", "fix-a: one", 100)
        self.tokens("T-1", "fix-a: two", 100)
        self.assertEqual(self.launch()[0], 2)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.cmd_launch(self.r, SimpleNamespace(names=["rev"], task="T-1", tree="fix-a", model=None,
                                                            diagnosis=None, review=True))
        self.assertEqual(code, 0)
        self.assertNotIn("NOTIFY", buf.getvalue())
        rows = run_history.jsonl(str(self.root / run_history.LAUNCHES))
        self.assertEqual(rows[-1]["readonly"], "review")
        self.assertEqual(run_history.history(str(self.root), ["T-1"], "fix-a")["launches"], 0)
        self.assertEqual(run_history.history(str(self.root), ["T-1"], "fix-a")["runs"], 2)

    def test_design_launch_is_marked_and_not_counted_but_a_build_launch_is(self):
        def launch(name, **kw):
            with redirect_stdout(io.StringIO()):
                code = tasks.cmd_launch(self.r, SimpleNamespace(names=[name], task="T-1", tree=None, model=None,
                                                                diagnosis=None, **kw))
                kind = next((a.get("readonly") for a in self.r.board()["agents"] if a["name"] == name), None)
                tasks.release(self.r, {name}, match_tree=False)
            return code, kind

        # two design rounds, then the build and its retry need no diagnosis; the next one does
        for name in ("d1", "d2"):
            self.assertEqual(launch(name, design=True), (0, "design"))
        self.assertEqual(run_history.jsonl(str(self.root / run_history.LAUNCHES))[-1]["readonly"], "design")
        for name in ("b1", "b2"):
            self.assertEqual(launch(name), (0, None))
        self.assertEqual(launch("b3")[0], 2)

    WHY = "runs timed out in the solver; root cause is the O(n^2) join; brief now scopes the join only"

    def prior_runs(self, n, minutes=10):
        for i in range(n):
            self.tokens("T-1", f"fix-a: run {i}", minutes)

    def test_hard_ceiling_allows_two_to_five_runs_with_diagnosis(self):
        for n in range(2, 6):
            with self.subTest(runs=n):
                self.tearDown()
                self.setUp()
                self.prior_runs(n)
                self.assertEqual(self.launch(diagnosis=self.WHY)[0], 0)

    def test_hard_ceiling_refuses_six_runs_even_with_diagnosis(self):
        self.prior_runs(6)
        code, out = self.launch(diagnosis=self.WHY)
        self.assertEqual(code, 2)
        self.assertIn("needs Anita's go-ahead", out)
        self.assertIn("--anita-ok", out)
        self.assertNotIn("taking", (self.root / "TASKS.md").read_text(encoding="utf-8"))

    def test_long_runs_count_as_runs_not_hours(self):
        self.tokens("T-1", "fix-a: long", 360)
        self.assertEqual(self.launch()[0], 0)

    def test_hard_ceiling_allowed_with_anita_ok(self):
        self.prior_runs(6)
        code, out = self.launch(diagnosis=self.WHY, anita_ok="Anita: yes, one more go")
        self.assertEqual(code, 0)
        self.assertIn("RECONSIDER WORKFLOW + NOTIFY ANITA:", out)
        self.assertIn("taking", (self.root / "TASKS.md").read_text(encoding="utf-8"))

    def test_anita_ok_without_diagnosis_still_refused(self):
        self.prior_runs(6)
        self.assertEqual(self.launch(anita_ok="Anita: yes")[0], 2)

    def test_hard_ceiling_review_still_exempt(self):
        self.prior_runs(6)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.cmd_launch(self.r, SimpleNamespace(names=["rev"], task="T-1", tree="fix-a", model=None,
                                                            diagnosis=None, review=True))
        self.assertEqual(code, 0)
        self.assertNotIn("refused", buf.getvalue())

    def test_landing_resets_the_task_count_but_an_unlanded_tree_keeps_it(self):
        def row(task, name, start):
            return {"task": task, "name": name + ": x", "minutes": 60, "start": start}
        old, new = "2026-12-01T10:00:00Z", "2026-12-04T10:00:00Z"
        with open(self.root / "notes" / "agent-tokens.jsonl", "w", encoding="utf-8") as f:
            for r in (row("T-1", "tree-a", old), row("T-1", "tree-a", old), row("T-1", "tree-b", new)):
                f.write(json.dumps(r) + "\n")
        # Exact schema written by agent-tree.mjs finish via landings.mjs
        landing = {"t": "2026-12-02T00:00:00Z", "tree": "tree-a", "task": "T-1", "tasks": ["T-1"],
                   "change": "fix", "commit": "abc1234", "decisions": {"added": 1, "removed": 0}, "lines": {"added": 5, "removed": 2}}
        with open(self.root / run_history.LANDINGS, "w", encoding="utf-8") as f:
            f.write(json.dumps(landing) + "\n")
        h = run_history.history(str(self.root), ["T-1"], "tree-b")
        self.assertEqual((h["runs"], h["hours"]), (1, 1.0))                      # only the post-landing run counts
        self.assertEqual(run_history.history(str(self.root), ["T-1"], "tree-b")["runs"], 1)
        # the same unlanded tree before any landing: thrashing still counts every run
        self.assertEqual(run_history.history(str(self.root), [], "tree-a")["runs"], 0)    # tree-a landed: reset
        self.assertEqual(run_history.history(str(self.root), [], "tree-b")["runs"], 1)
        with open(self.root / "notes" / "agent-tokens.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row(None, "tree-b", new)) + "\n")
        self.assertEqual(run_history.history(str(self.root), ["T-1"], "tree-b")["runs"], 2)

    def test_left_landing_keeps_the_open_task_count_but_a_closing_one_resets_it(self):
        old = "2026-12-01T10:00:00Z"
        with open(self.root / "notes" / "agent-tokens.jsonl", "w", encoding="utf-8") as f:
            for _ in range(2):
                f.write(json.dumps({"task": "T-1", "name": "tree-a: x", "minutes": 60, "start": old}) + "\n")
        base = {"tree": "tree-a", "change": "fix", "commit": "abc1234"}
        # agent-tree.mjs finish --left T-1: the task stays open, so it is in `left` and not in `tasks`
        left = {**base, "t": "2026-12-02T00:00:00Z", "task": "", "tasks": [], "left": ["T-1"]}
        with open(self.root / run_history.LANDINGS, "w", encoding="utf-8") as f:
            f.write(json.dumps(left) + "\n")
        h = run_history.history(str(self.root), ["T-1"], None)
        self.assertEqual((h["runs"], h["hours"]), (2, 2.0))
        self.assertEqual(run_history.history(str(self.root), ["T-1"], "tree-a")["runs"], 2)
        # a later landing that closes T-1 still ends its count
        done = {**base, "t": "2026-12-03T00:00:00Z", "task": "T-1", "tasks": ["T-1"], "left": []}
        with open(self.root / run_history.LANDINGS, "a", encoding="utf-8") as f:
            f.write(json.dumps(done) + "\n")
        self.assertEqual(run_history.history(str(self.root), ["T-1"], None)["runs"], 0)

    def test_retry_excludes_only_runs_before_their_own_tree_landed(self):
        old, new = "2026-12-01T10:00:00Z", "2026-12-04T10:00:00Z"
        run_history.append(self.root / run_history.LAUNCHES,
                           {"t": old, "tasks": ["T-1"], "tree": "tree-a", "name": "builder"})
        for name, start in [("builder", old), ("tree-b", old), ("tree-a", new)]:
            run_history.append(self.root / "notes/agent-tokens.jsonl",
                               {"task": "T-1", "name": name, "start": start, "minutes": 60})
        run_history.append(self.root / run_history.LANDINGS,
                           {"t": "2026-12-02T00:00:00Z", "tree": "TREE-A", "tasks": [], "left": ["T-1"]})
        h = run_history.history(self.root, ["T-1"], unlanded=True)
        self.assertEqual((h["runs"], h["hours"], h["launches"]), (2, 2, 0))

    def test_retry_uses_launch_time_when_session_started_before_previous_landing(self):
        run_history.append(self.root / run_history.LANDINGS,
                           {"t": "2026-12-26T01:43:01Z", "tree": "t1", "tasks": [], "left": ["T-1"]})
        run_history.append(self.root / run_history.LAUNCHES,
                           {"t": "2026-12-26T01:44:32Z", "tree": "t1", "tasks": ["T-1"], "name": "t1"})
        run_history.append(self.root / "notes/agent-tokens.jsonl",
                           {"task": "T-1", "name": "t1", "start": "2026-12-26T01:39:19Z",
                            "at": "2026-12-26T03:05:50Z", "minutes": 86})
        h = run_history.history(self.root, ["T-1"], "t2", unlanded=True)
        self.assertEqual((h["runs"], h["hours"]), (1, 1.43))

    def test_retry_gate_ignores_landed_runners_and_launches_on_another_tree(self):
        for name in ("first", "second"):
            self.runner("codex", name, "T-1", "fix-a", 10, launch=True)
        run_history.append(self.root / run_history.LANDINGS,
                           {"t": "2099-01-01T00:00:00Z", "tree": "fix-a", "tasks": [], "left": ["T-1"]})
        self.assertTrue(tasks.retry_gate(self.r, ["T-1"], "fix-b", None))

    def test_landing_schema_variants_task_string_list_and_at(self):
        old, after = "2026-12-01T10:00:00Z", "2026-12-04T10:00:00Z"
        with open(self.root / "notes" / "agent-tokens.jsonl", "w", encoding="utf-8") as f:
            for r in (
                {"task": "T-1", "name": "t1: a", "minutes": 30, "start": old},
                {"task": "T-2", "name": "t1: b", "minutes": 30, "start": old},
                {"task": "T-3", "name": "t3: a", "minutes": 30, "start": old},
                {"task": "T-3", "name": "t3: b", "minutes": 30, "start": after},
            ):
                f.write(json.dumps(r) + "\n")
        with open(self.root / run_history.LANDINGS, "w", encoding="utf-8") as f:
            # Older landings.mjs row with comma-separated `task` string only
            f.write(json.dumps({"t": "2026-12-02T00:00:00Z", "tree": "t1", "task": "T-1, T-2", "change": "fix"}) + "\n")
            # Alternative `at` timestamp and `task` as list
            f.write(json.dumps({"at": "2026-12-03T00:00:00Z", "tree": "t3", "task": ["T-3"]}) + "\n")
        self.assertEqual(run_history.history(str(self.root), ["T-1"], "t1")["runs"], 0)
        self.assertEqual(run_history.history(str(self.root), ["T-2"], None)["runs"], 0)
        self.assertEqual(run_history.history(str(self.root), ["T-3"], "t3")["runs"], 1)

    def test_taskless_launch_of_several_names_skips_the_gate(self):
        self.tokens(None, "a: x", 500)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.cmd_launch(self.r, SimpleNamespace(names=["a", "b"], task=None, tree=None, model=None,
                                                            diagnosis=None, no_task="bookkeeping"))
        self.assertEqual(code, 0)
        self.assertEqual(run_history.jsonl(str(self.root / run_history.LAUNCHES))[-1]["no_task"], "bookkeeping")

    def bare_launch(self, name, **kw):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.cmd_launch(self.r, SimpleNamespace(names=[name], task=None, tree=None, model=None,
                                                            diagnosis=None, **kw))
        return code, buf.getvalue()

    def test_launch_without_task_warns_and_goes_ahead(self):
        code, out = self.bare_launch("tool-fix")
        self.assertEqual(code, 0)
        self.assertIn("warning: a launch with no task", out)
        self.assertEqual(run_history.jsonl(str(self.root / run_history.LAUNCHES))[-1]["tasks"], [])

    def test_task_number_in_name_becomes_the_task_when_open(self):
        (self.root / "TASKS.md").write_text(TASKS_MD + "- T-5490 [P2] {L:x} Reconcile.\n", encoding="utf-8")
        for name, want in (("t5490-reconcile", ["T-5490"]), ("fix-t4153-doubleup", [])):
            self.assertEqual(self.bare_launch(name)[0], 0)
            self.assertEqual(run_history.jsonl(str(self.root / run_history.LAUNCHES))[-1]["tasks"], want)

    def test_folded_ids_count_with_the_task(self):
        (self.root / "TASKS.md").write_text(TASKS_MD + "  - Other: Folds in T-7, T-8. Their notes: x\n- T-3 [P2] {L:x} Later.\n", encoding="utf-8")
        self.tokens("T-7", "a: x", 60)
        self.tokens("T-8", "b: x", 30)
        self.tokens("T-2", "c: x", 30)
        self.tokens("T-3", "d: x", 30)
        h = run_history.history(str(self.root), ["T-2"], None)
        self.assertEqual((h["runs"], h["hours"]), (3, 2.0))
        self.assertEqual(run_history.history(str(self.root), ["T-3"], None)["runs"], 1)
        self.assertEqual(run_history.history(str(self.root), ["T-7"], None)["runs"], 1)

    def test_anita_ok_is_stored_on_the_launch_row(self):
        self.prior_runs(6)
        self.launch(diagnosis=self.WHY, anita_ok="Anita: yes, one more go")
        self.assertEqual(run_history.jsonl(str(self.root / run_history.LAUNCHES))[-1]["anita_ok"], "Anita: yes, one more go")

    def test_stopped_runs_do_not_trip_retry_gate(self):
        self.runner("claude", "fix-a", "T-1", "fix-a", 90, status="stopped", launch=True)
        self.runner("gemini", "fix-a", "T-1", "fix-a", 90, status="stopped", launch=True)
        code, out = self.launch()
        self.assertEqual(code, 0)
        self.assertNotIn("RECONSIDER WORKFLOW", out)
        self.assertNotIn("Not launched", out)

    def test_failed_timeout_done_runs_still_trip_retry_gate(self):
        self.runner("claude", "fix-a", "T-1", "fix-a", 15, status="failed", launch=True)
        self.runner("gemini", "fix-a", "T-1", "fix-a", 15, status="timeout", launch=True)
        code, out = self.launch()
        self.assertEqual(code, 2)
        self.assertIn("Not launched", out)

        self.runner("claude", "fix-b", "T-2", "fix-b", 15, status="done", launch=True)
        self.runner("gemini", "fix-b", "T-2", "fix-b", 15, status="failed", launch=True)
        code, out = self.launch(task="T-2", name="fix-b")
        self.assertEqual(code, 2)
        self.assertIn("Not launched", out)

    def test_new_task_on_long_lived_tree_does_not_inherit_other_tasks_runs(self):
        self.runner("claude", "long-tree", "T-1", "long-tree", 30, status="done", launch=True)
        self.runner("gemini", "long-tree", "T-1", "long-tree", 30, status="done", launch=True)
        self.assertEqual(run_history.history(str(self.root), ["T-2"], "long-tree")["runs"], 0)
        self.assertEqual(run_history.history(str(self.root), ["T-1"], "long-tree")["runs"], 2)
        code_b, _ = self.launch(task="T-2", name="long-tree")
        self.assertEqual(code_b, 0)
        self.r.save_board({"agents": [], "upnext": []})
        code_a, out_a = self.launch(task="T-1", name="long-tree")
        self.assertEqual(code_a, 2)
        self.assertIn("Not launched", out_a)

    def test_launch_auto_retires_stale_same_tree_rows_only(self):
        # Prior finished + crashed rows on tree fix-a should retire; live runner + Claude subagent stay.
        self.runner("gemini", "done-old", "T-1", "fix-a", 20, status="done")
        self.runner("claude", "dead-old", "T-2", "fix-a", 20, status="running", pid=99999999)
        self.runner("claude", "live-now", "", "fix-a", 5, status="running", pid=os.getpid(),
                    born=run_history.born(os.getpid()))
        self.r.save_board({
            "agents": [
                {"name": "done-old", "tree": "fix-a", "task": "T-1"},
                {"name": "dead-old", "tree": "fix-a", "task": "T-2"},
                {"name": "live-now", "tree": "fix-a", "task": ""},
                {"name": "subagent", "tree": "fix-a", "task": ""},
            ],
            "upnext": [],
        })
        (self.root / "TASKS.md").write_text(
            "# Tasks\n\n"
            "- T-1 [P2] {L:x} First task. (taking, 2026-12-06, agent done-old)\n"
            "- T-2 [P2] {L:x} Second task. (taking, 2026-12-06, agent dead-old)\n",
            encoding="utf-8",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = tasks.cmd_launch(
                self.r,
                SimpleNamespace(names=["fix-a-2"], task="T-1", tree="fix-a", model=None,
                                diagnosis=self.WHY, anita_ok=None, trivial="test launch"),
            )
        self.assertEqual(code, 0)
        names = {a["name"] for a in self.r.board()["agents"]}
        self.assertEqual(names, {"live-now", "subagent", "fix-a-2"})
        tasks_text = (self.root / "TASKS.md").read_text(encoding="utf-8")
        self.assertIn("agent fix-a-2)", tasks_text)
        self.assertNotIn("agent done-old)", tasks_text)
        self.assertNotIn("agent dead-old)", tasks_text)


class LandedInPieces(Fixture):
    def test_launch_warns_from_the_second_left_landing_and_goes_ahead(self):
        path = str(self.root / run_history.LANDINGS)
        for n in (1, 2):
            run_history.append(path, {"t": "2026-12-02T00:00:00Z", "tree": f"t{n}", "tasks": [], "left": ["T-1"]})
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = tasks.cmd_launch(self.r, SimpleNamespace(names=["a"], task="T-1", tree=None, model=None,
                                                                diagnosis=None))
            self.assertEqual(code, 0)
            self.assertEqual("T-1 has landed in pieces 2 times" in buf.getvalue(), n == 2)


class TreeHealth(Fixture):
    def test_runs_hours_files_and_behind(self):
        repo = self.maps / "fix-a"
        repo.mkdir()
        g = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
        g("init", "-q", "-b", "master")
        (repo / "trainworld").mkdir()
        (repo / "trainworld" / "a.py").write_text("x = 1\n", encoding="utf-8")
        g("add", "-A")
        g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "one")
        g("checkout", "-q", "-b", "tw/fix-a")
        (repo / "trainworld" / "a.py").write_text("x = 2\n", encoding="utf-8")
        (repo / "trainworld" / "b.py").write_text("y = 1\n", encoding="utf-8")
        g("checkout", "-q", "master")
        g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "two")
        g("checkout", "-q", "tw/fix-a")
        self.tokens("T-1", "fix-a: one", 60)
        self.tokens("T-1", "someone: two", 30)
        board = {"agents": [{"name": "fix-a", "task": "T-1", "tree": "fix-a"}]}
        line = handoff.tree_health(str(self.root), str(repo), board)
        self.assertEqual(line, "fix-a: runs 2, 1.5 h, 2 files changed, 1 behind [RETRY LIMIT: launch needs --diagnosis]")


class BusyTrees(Fixture):
    def test_command_tree_reads_the_name_once_for_board_and_removal(self):
        for arg in ("--tree t103", "--tree=t103", '--tree "t103"', "--tree c:/maps/.tw-trees/t103",
                    '--tree "c:/maps/.tw-trees/t103"', r'--tree="c:\my maps\.tw-trees\t103"'):
            with self.subTest(arg=arg):
                cmd = f"agent_cargo.py {arg} figures"
                self.assertEqual(run_history.COMMAND_TREE.search(cmd).group(1), "t103")
                self.assertEqual(run_history.COMMAND_TREE.findall(cmd), ["t103"])

    def removal(self, claims, lines):
        for name in ("t780", "t7806", "t7806b"):
            (self.maps / ".tw-trees" / name).mkdir(parents=True)
        ledger = self.maps / "cores.json"
        ledger.write_text(json.dumps({"claims": claims}), encoding="utf-8")
        with mock.patch.object(run_history._cores(), "ledger_path", return_value=ledger) as read, \
                mock.patch.object(handoff, "process_lines", return_value=lines) as processes:
            busy = run_history.busy_trees(self.root, processes=True, exclude_processes={3})
            read.assert_called_once()
            processes.assert_called_once()
            return set(busy)

    def test_removal_keeps_hand_and_rust_claims_until_expired(self):
        now = time.time()
        self.assertEqual(self.removal([{"name": "t7806", "t": now}, {"name": "rust-t7806b", "t": now},
                                      {"name": "rust-t780", "t": 1}], ["1 python"]), {"t7806", "t7806b"})

    def test_removal_keeps_process_paths_and_tree_arguments_without_matching_prefixes(self):
        lines = ['3 node .tw-trees/t780/check.mjs', '1 "c:/maps/.tw-trees/t7806/trainworld/sim/target/test.exe"', '2 agent_cargo.py --tree=t7806b check']
        self.assertEqual(self.removal([], lines), {"t7806", "t7806b"})

    def test_removal_stops_if_processes_are_unknown(self):
        with self.assertRaisesRegex(RuntimeError, "list processes"):
            self.removal([], None)

    def test_removal_stops_if_claims_are_unknown(self):
        with mock.patch.object(run_history._cores(), "ledger_path", return_value=self.maps / "missing"), \
                self.assertRaises(FileNotFoundError):
            run_history.busy_trees(self.root, processes=True)

    def _builder(self, name, tree, started_s, log_lines=(), timeout=None):
        d = self.maps / "artifacts" / "trainworld" / "claude" / "builders" / f"{name}-{time.time_ns()}"
        d.mkdir(parents=True)
        st = {"name": name, "kind": "builder", "started": time.strftime(LOCAL, time.localtime(started_s)), "tree": tree, "task": "T-1"}
        if timeout is not None:
            st["timeout"] = timeout
        (d / "state.json").write_text(json.dumps(st), encoding="utf-8")
        if log_lines:
            (d / "guard.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        return d

    def test_runner_running_done_and_resumed_since(self):
        self.runner("gemini", "g1", "T-1", "t1", 5, status="running", pid=4242)
        with mock.patch.object(run_history, "run_alive", side_effect=lambda r: r.get("status") == "running"):
            busy = run_history.busy_trees(str(self.root))
            self.assertIn("t1", busy)
            self.assertIn("gemini, pid 4242", busy["t1"])

        # Mark done: no longer busy without since
        state_path = next((self.maps / "artifacts" / "trainworld" / "gemini" / "agents").glob("*/state.json"))
        st = json.loads(state_path.read_text(encoding="utf-8"))
        now_s = time.time()
        st["status"] = "done"
        st["resumed"] = time.strftime(LOCAL, time.localtime(now_s - 5))
        state_path.write_text(json.dumps(st), encoding="utf-8")
        with mock.patch.object(run_history, "run_alive", return_value=False):
            self.assertEqual(run_history.busy_trees(str(self.root)), {})
            # Resumed after since -> busy
            busy = run_history.busy_trees(str(self.root), since=now_s - 10)
            self.assertIn("t1", busy)
            self.assertIn("resumed", busy["t1"])
            # Resumed before since -> not busy
            self.assertEqual(run_history.busy_trees(str(self.root), since=now_s), {})

    def test_builder_handback_activity_and_stale_timeout(self):
        now_s = time.time()
        t0 = time.strftime(LOCAL, time.localtime(now_s - 60))
        t1 = time.strftime(LOCAL, time.localtime(now_s - 30))
        t2 = time.strftime(LOCAL, time.localtime(now_s - 10))

        # No handback yet -> busy
        self._builder("b-open", "t-open", now_s - 60, [f"{t0} Bash allow git status"])
        # Ended with SubagentHandback allow -> not busy
        self._builder("b-done", "t-done", now_s - 60, [f"{t0} Bash allow git status", f"{t1} SubagentHandback allow"])
        # Activity after SubagentHandback allow -> busy
        self._builder("b-resumed", "t-resumed", now_s - 60,
                      [f"{t0} SubagentHandback allow", f"{t2} Edit allow foo.py"])
        # Crashed without handback long past hard stop + grace -> not busy
        self._builder("b-stale", "t-stale", now_s - 4 * 3600, timeout=120)

        busy = run_history.busy_trees(str(self.root))
        self.assertIn("t-open", busy)
        self.assertIn("builder, session open", busy["t-open"])
        self.assertNotIn("t-done", busy)
        self.assertIn("t-resumed", busy)
        self.assertNotIn("t-stale", busy)

        # Float since later in the same second as handback does not false-positive
        t1_epoch = run_history.local_epoch(t1)
        self.assertNotIn("t-done", run_history.busy_trees(str(self.root), since=t1_epoch + 0.5))
        # Since before handback catches the activity
        self.assertIn("t-done", run_history.busy_trees(str(self.root), since=t1_epoch - 5))


if __name__ == "__main__":
    unittest.main()
