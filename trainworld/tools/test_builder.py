"""Unit tests for builder.py, the guard of tw-builder subagents: they get exactly a claude_agent.py worker's permissions.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_builder.py
"""
import argparse
import io
import json
import os
import re
import sys
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import agent_cargo  # noqa: E402
import builder  # noqa: E402
import claude_agent  # noqa: E402
import gemini_agent  # noqa: E402
import reports  # noqa: E402
import run_history  # noqa: E402
import testroot  # noqa: E402
import worker_allowlist  # noqa: E402
import worker_clock  # noqa: E402

AGENT_FILE = TOOLS.parents[1] / ".claude" / "agents" / "tw-builder.md"


class BuilderGuardTests(unittest.TestCase):
    def setUp(self):
        self.maps = testroot.make(self).parent
        self.tree = self.maps / ".tw-trees" / "t1"
        (self.tree / "trainworld" / "app").mkdir(parents=True)
        (self.tree / ".git").write_text("gitdir: x\n", encoding="utf-8")
        self.run = builder.runs_dir() / "b1-20261209-120000"
        self.run.mkdir(parents=True)
        (self.run / "state.json").write_text(json.dumps({"name": "b1", "tree": "t1", "task": "T-1"}), encoding="utf-8")
        self.transcript = self.maps / "agent-a1.jsonl"
        self.prompt(builder.agent_prompt(self.run, self.tree))

    def prompt(self, text, path=None):
        lines = [{"type": "user", "message": {"role": "user", "content": text}},
                 {"type": "assistant", "message": {"content": [{"type": "text", "text": "ok"}]}}]
        (path or self.transcript).write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")

    def call(self, tool, agent="a1", agent_type="tw-builder", transcript=None, **tool_input):
        data = {"session_id": "s1", "agent_id": agent, "agent_type": agent_type, "tool_name": tool,
                "tool_input": tool_input, "agent_transcript_path": str(transcript or self.transcript)}
        return builder.judge(data, [])

    def decision(self, *a, **k):
        v = self.call(*a, **k)
        return v[0] if v else None

    def test_other_agents_and_the_orchestrator_get_no_decision(self):
        for agent_type in ("general-purpose", None):
            self.assertIsNone(self.call("Bash", agent_type=agent_type, command="rm -rf trainworld"))
            self.assertIsNone(self.call("Edit", agent_type=agent_type, file_path="C:/x/y.py"))

    def test_unbound_builder_only_reads(self):
        other = self.maps / "agent-a2.jsonl"
        self.prompt("Fix the thing in .tw-trees/t1", other)
        self.assertEqual(self.decision("Read", agent="a2", transcript=other, file_path="C:/x/prompt.md"), "allow")
        v = self.call("Bash", agent="a2", transcript=other, command="git status")
        self.assertEqual(v[0], "deny")
        self.assertIn("Builder run", v[1])
        self.assertEqual(self.decision("Write", agent="a2", transcript=other, file_path=str(self.tree / "a.py")), "deny")
        self.assertIsNone(self.call("SubagentHandback", agent="a2", transcript=other, message="started wrong"))

    def test_reads_into_inbox_folder_are_refused(self):
        import inbox
        target = str(inbox.inbox_dir() / "inbox-world.json")
        # Both bound and unbound builders must be denied Read, Grep, and Glob on the inbox folder.
        self.assertEqual(self.decision("Read", file_path=target), "deny")
        self.assertEqual(self.decision("Read", file_path=r"C:\Users\someone\.trainworld-inbox\inbox-world.json"), "deny")
        self.assertEqual(self.decision("Grep", path=str(inbox.inbox_dir()), pattern="token"), "deny")
        self.assertEqual(self.decision("Grep", path=str(self.maps.parent), pattern="token"), "deny")
        self.assertEqual(self.decision("Grep", path=str(self.maps), glob="inbox-*.json", pattern="token"), "deny")
        self.assertEqual(self.decision("Glob", path=str(self.maps), pattern="**/.trainworld-inbox/*"), "deny")
        other = self.maps / "agent-a2.jsonl"
        self.prompt("Fix the thing in .tw-trees/t1", other)
        self.assertEqual(self.decision("Read", agent="a2", transcript=other, file_path=target), "deny")

    def test_allowed_bash_runs_from_the_tree_with_the_worker_env(self):
        v = self.call("Bash", command="git status --short", description="status", run_in_background=False)
        self.assertEqual(v[0], "allow")
        new = v[2]
        self.assertEqual((new["description"], new["run_in_background"]), ("status", False))
        head, export, cmd = new["command"].split("\n")
        self.assertEqual(head, f"cd {builder._bash_path(self.tree)} || exit 1")
        self.assertEqual(cmd, "git status --short")
        self.assertIn("unset CLAUDE_CODE_MESSAGING_SOCKET CLAUDE_CODE_MESSAGING_TOKEN;", export)
        self.assertIn("TW_WORKER_RUN=b1-20261209-120000", export)
        self.assertIn("TW_WORKER_TASK=T-1", export)
        self.assertIn("TW_WORKER_TREE=", export)
        self.assertNotIn("TW_WORKER_QUESTION=", export)
        self.assertIn(f"PATH={builder._bash_path(worker_allowlist.venv_scripts())}:\"$PATH\"", export)
        for ok in ("npm run check --prefix trainworld/app", "venv/Scripts/python.exe trainworld/tools/agent_cargo.py check",
                   "node trainworld/checks/wait.mjs a.log done 60", "git diff --stat && git log --oneline -3",
                   "timeout 60 npm run check --prefix trainworld/app 2>&1"):
            self.assertEqual(self.decision("Bash", command=ok), "allow", ok)

    def test_refused_bash_as_a_worker_is_refused(self):
        for bad in ("git commit -m x", "git status && git push", "git stash", "rm -rf trainworld", "curl https://x",
                    "venv/Scripts/python.exe trainworld/tools/tasks.py list", "python trainworld/tools/builder.py new x",
                    "node -e 1", "cat a > b", "aws s3 ls", "cd trainworld && git status", "git -c core.x=1 status",
                    "cargo test", "node trainworld/checks/smoke.mjs", "X=1 node trainworld/checks/x.mjs"):
            v = self.call("Bash", command=bad)
            self.assertEqual(v[0], "deny", bad)
            self.assertIsNone(v[2])

    def test_edits_only_in_the_tree_and_scratch(self):
        scratch = worker_allowlist.scratch_dir("t1")
        for path in (self.tree / "trainworld" / "app" / "a.ts", f"{scratch}/shot.png",
                     builder._bash_path(self.tree / "trainworld" / "notes" / "T-1.md")):
            self.assertEqual(self.decision("Edit", file_path=str(path)), "allow", path)
        for path in (self.tree / "trainworld" / "TASKS.md", self.tree / "trainworld" / "CLAUDE.md",
                     self.tree / ".claude" / "settings.json", self.tree / ".git" / "config",
                     self.tree / "trainworld" / "data" / "x.json", self.tree / "venv" / "a.py",
                     self.maps / "trainworld" / "app" / "a.ts", self.maps / ".tw-trees" / "t2" / "a.ts",
                     worker_allowlist.scratch_dir("t2") + "/a.png", "trainworld/app/a.ts"):
            self.assertEqual(self.decision("Write", file_path=str(path)), "deny", path)

    def test_tools_a_worker_lacks_are_refused(self):
        for tool in (*claude_agent.DISALLOWED_TOOLS, "Skill", "Monitor", "mcp__x__y", "EnterWorktree"):
            self.assertEqual(self.decision(tool), "deny", tool)
        for tool in builder.QUIET_TOOLS:
            self.assertIsNone(self.call(tool), tool)

    def test_a_run_belongs_to_one_builder(self):
        self.assertEqual(self.decision("Bash", command="git status"), "allow")
        twin = self.maps / "agent-a3.jsonl"
        self.prompt(builder.agent_prompt(self.run, self.tree), twin)
        v = self.call("Bash", agent="a3", transcript=twin, command="git status")
        self.assertEqual(v[0], "deny")
        self.assertIn("builder a1's", v[1])
        self.assertEqual(self.decision("Bash", command="git log"), "allow")

    def test_oversized_delivery_refused(self):
        verdict = self.call("SubagentHandback", message="x" * 6001)
        self.assertEqual(verdict[0], "deny")
        self.assertIn("6,000 characters and 40 lines", verdict[1])
        self.assertEqual(self.decision("SendMessage", to="main", message="x" * 6001), "deny")
        self.assertIsNone(self.decision("SendMessage", to="helper", message="x" * 6001))

    def test_report_held_while_sim_is_unchecked(self):
        with mock.patch.object(gemini_agent, "report_held", return_value="sim/ changed since its last passing check"):
            v = self.call("SubagentHandback", message="done")
            self.assertEqual(v[0], "deny")
            self.assertIn("sim/ changed", v[1])
            # Second hold in the same session lets the handback through so a stuck builder ends instead of looping.
            self.assertEqual(self.decision("SubagentHandback", message="done"), "allow")
        # After an allowed handback (resumed session), the hold budget starts fresh.
        builder.write_log(self.run, "SubagentHandback allow done")
        with mock.patch.object(gemini_agent, "report_held", return_value="sim/ changed"):
            self.assertEqual(self.decision("SubagentHandback", message="done"), "deny")
        with mock.patch.object(gemini_agent, "report_held", return_value=None):
            self.assertEqual(self.decision("SubagentHandback", message="done"), "allow")

    def run_hook_raw(self, payload):
        out = io.StringIO()
        stdin = mock.Mock()
        stdin.buffer.read.return_value = payload.encode("utf-8")
        with mock.patch.object(sys, "stdin", stdin), redirect_stdout(out):
            builder.hook()
        return json.loads(out.getvalue()) if out.getvalue().strip() else None

    def run_hook(self, payload):
        raw = self.run_hook_raw(payload)
        return raw["hookSpecificOutput"] if raw else None

    def test_hook_fails_closed_for_builders_only(self):
        call = {"agent_id": "a1", "agent_type": "tw-builder", "tool_name": "Bash", "tool_input": {"command": "git status"},
                "agent_transcript_path": str(self.transcript)}
        self.assertEqual(self.run_hook(json.dumps(call))["permissionDecision"], "allow")
        self.assertIn("git status", (self.run / builder.LOG).read_text(encoding="utf-8"))
        with mock.patch.object(builder, "bound_run", side_effect=RuntimeError("boom")):
            out = self.run_hook(json.dumps(call))
            self.assertEqual((out["permissionDecision"], "boom" in out["permissionDecisionReason"]), ("deny", True))
            self.assertIsNone(self.run_hook(json.dumps({**call, "agent_type": "Explore"})))
        self.assertEqual(self.run_hook("not json")["permissionDecision"], "deny")

    def test_new_writes_the_run_and_prints_the_agent_call(self):
        brief = self.maps / "brief.md"
        brief.write_text("Do T-2.\n", encoding="utf-8")
        a = argparse.Namespace(name="b2", brief=str(brief), task=None, tree="t1", new_tree=False, model="sonnet")
        bad = io.StringIO()
        with redirect_stdout(bad):
            self.assertEqual(builder.new(a), 1)
        self.assertIn("half-made", bad.getvalue())
        self.assertEqual(list(builder.runs_dir().glob("b2-*")), [])
        out = io.StringIO()
        with mock.patch.object(gemini_agent, "tree_unready", return_value=None), redirect_stdout(out):
            self.assertEqual(builder.new(a), 0)
        run = next(builder.runs_dir().glob("b2-*"))
        prompt = (run / "prompt.md").read_text(encoding="utf-8")
        self.assertIn("Worker rules", prompt)
        self.assertTrue(prompt.rstrip().endswith("Do T-2."))
        self.assertIn(builder.GAME, prompt)
        self.assertIn(f"Builder run: {run.name}", out.getvalue())
        self.assertIn("subagent_type: tw-builder", out.getvalue())
        state = json.loads((run / "state.json").read_text(encoding="utf-8"))
        self.assertEqual((state["kind"], state["timeout"]), ("builder", worker_clock.LIMIT_MIN))
        self.assertTrue(Path(worker_allowlist.scratch_dir("t1")).is_dir())

    def test_subagent_stop_keeps_agents_with_tree_and_releases_treeless(self):
        tw = self.maps / "trainworld"
        (tw / "TASKS.md").write_text(
            "## P1\n\n"
            "- T-1 [P1] builder task (taking, 2026-12-09, agent b1)\n"
            "- T-2 [P1] plain tree task (taking, 2026-12-09, agent p1)\n"
            "- T-3 [P1] treeless task (taking, 2026-12-09, agent r1)\n",
            encoding="utf-8",
        )
        board_path = tw / "notes" / "board-live.json"
        board_path.write_text(json.dumps({"agents": [
            {"name": "b1", "task": "T-1", "tree": "t1"},
            {"name": "p1", "task": "T-2", "tree": "t2"},
            {"name": "r1", "task": "T-3"},
        ], "upnext": []}), encoding="utf-8")
        box = reports.Box(str(tw))
        box.register("sess-12345678")

        def run_stop(agent_id, desc, agent_type):
            tr = self.maps / f"agent-{agent_id}.jsonl"
            tr.write_text(
                json.dumps({"type": "user", "message": {"role": "user", "content": desc}}) + "\n",
                encoding="utf-8",
            )
            tr.with_suffix(".meta.json").write_text(
                json.dumps({"description": desc, "agentType": agent_type, "spawnDepth": 1}),
                encoding="utf-8",
            )
            payload = json.dumps({
                "session_id": "sess-12345678",
                "agent_id": agent_id,
                "agent_transcript_path": str(tr),
                "last_assistant_message": "Code written.\nEND OF REPORT",
            })
            stdin = mock.Mock()
            stdin.buffer.read.return_value = payload.encode("utf-8")
            with mock.patch.object(sys, "argv", ["reports.py", "--root", str(tw), "hook"]), \
                    mock.patch.object(sys, "stdin", stdin), \
                    mock.patch("tasks.refresh_board"):
                self.assertEqual(reports.main(), 0)

        run_stop("a-builder", "b1: T-1", builder.AGENT_TYPE)
        run_stop("a-plain-tree", "p1: T-2", "general-purpose")
        run_stop("a-treeless", "r1: T-3", "general-purpose")

        agents = [a["name"] for a in json.loads(board_path.read_text(encoding="utf-8"))["agents"]]
        self.assertEqual(agents, ["b1", "p1"])
        tasks_text = (tw / "TASKS.md").read_text(encoding="utf-8")
        self.assertIn("(taking, 2026-12-09, agent b1)", tasks_text)
        self.assertIn("(taking, 2026-12-09, agent p1)", tasks_text)
        self.assertNotIn("agent r1", tasks_text)
        import tasks
        _, upnext, others, _ = tasks.start_candidates(tasks.Root(str(tw)))
        self.assertEqual(upnext + others, ["T-3"])

    def test_spinning_sees_builder_run_folder_and_builder_is_not_stale(self):
        tw = self.maps / "trainworld"
        now_local = time.strftime("%Y-%m-%d %H:%M:%S")
        (self.run / "state.json").write_text(
            json.dumps({"name": "b1", "kind": "builder", "started": now_local, "tree": "t1", "task": "T-1"}),
            encoding="utf-8",
        )
        row = {"name": "b1", "task": "T-1", "tree": "t1", "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.assertEqual(run_history.run_folder(str(tw), row), self.run.name)
        self.assertEqual(run_history.stale_runner_agents(str(tw), [row]), set())

    def test_builder_call_pumps_spinning_and_survives_pump_error(self):
        import inbox
        log = agent_cargo.runs_log(str(self.tree / "trainworld" / "sim"))
        with mock.patch.dict(os.environ, {"TW_WORKER_RUN": self.run.name}):
            for _ in range(agent_cargo.RERUN_SOFT):
                agent_cargo.log_run(log, "foo", 101, 1.0)
        sent = []
        with mock.patch.object(inbox, "send", side_effect=lambda msg, tw=None, roles=None: sent.append((msg, roles)) or roles[0]):
            self.assertEqual(self.decision("Bash", command="git status"), "allow")
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0][0].startswith("[spinning, automatic] b1 (T-1) ran `agent_cargo.py test foo` 3 times"))

        with mock.patch.object(gemini_agent, "pump_spinning", side_effect=RuntimeError("boom")):
            self.assertEqual(self.decision("Bash", command="git status"), "allow")

    def test_stop_hook_announces_only_for_non_live_session(self):
        import inbox
        tw = self.maps / "trainworld"
        live_sid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        old_sid = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
        (tw / "notes" / "handoff.md").write_text(f"# Handoff\nOrchestrator: session {live_sid}, name main-orch\n", encoding="utf-8")
        box = reports.Box(str(tw))
        box.register(live_sid)
        box.register(old_sid)

        def run_stop(sid, agent_id, desc, text):
            tr = self.maps / f"{agent_id}.jsonl"
            tr.write_text(json.dumps({"type": "user", "message": {"role": "user", "content": desc}}) + "\n", encoding="utf-8")
            tr.with_suffix(".meta.json").write_text(
                json.dumps({"description": desc, "agentType": builder.AGENT_TYPE, "spawnDepth": 1}),
                encoding="utf-8",
            )
            payload = json.dumps({
                "session_id": sid,
                "agent_id": agent_id,
                "agent_transcript_path": str(tr),
                "last_assistant_message": text,
            })
            stdin = mock.Mock()
            stdin.buffer.read.return_value = payload.encode("utf-8")
            with mock.patch.object(sys, "argv", ["reports.py", "--root", str(tw), "hook"]), \
                    mock.patch.object(sys, "stdin", stdin), \
                    mock.patch("tasks.refresh_board"):
                self.assertEqual(reports.main(), 0)

        sent = []
        with mock.patch.object(inbox, "send", side_effect=lambda msg, tw=None, roles=None: sent.append((msg, roles)) or roles[0]):
            run_stop(live_sid, "a-live", "b1: T-1", "live report body")
            self.assertEqual(sent, [])
            run_stop(old_sid, "a-old", "b1: T-1", "secret old report body")
            self.assertEqual(len(sent), 1)
            msg, roles = sent[0]
            self.assertEqual(roles, ("main", "world"))
            self.assertTrue(msg.startswith("[report, automatic] "))
            self.assertIn("(T-1) reported: r-", msg)
            self.assertNotIn("secret old report body", msg)

    def test_time_limit_enforces_wrapup_and_resets_after_handback(self):
        def fmt(epoch):
            return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(epoch))

        t0 = 1765290000.0
        self.assertEqual(worker_clock.times(t0, 30), (t0 + 15 * 60, t0 + 30 * 60, t0 + 35 * 60))
        self.assertEqual(worker_clock.times(t0, 120), (t0 + 100 * 60, t0 + 120 * 60, t0 + 125 * 60))
        (self.run / "state.json").write_text(
            json.dumps({"name": "b1", "kind": "builder", "started": fmt(t0), "tree": "t1", "task": "T-1", "timeout": 30}),
            encoding="utf-8",
        )
        note = gemini_agent.notes_file(self.tree, "T-1", "b1")

        # Before warning (14 min): allowed with no additionalContext
        with mock.patch.object(builder.time, "time", return_value=t0 + 14 * 60):
            out = builder._out(*self.call("Bash", command="git status"))["hookSpecificOutput"]
            self.assertEqual(out["permissionDecision"], "allow")
            self.assertNotIn("additionalContext", out)

        # Past warning (16 min): first call gets warning in additionalContext and logs once; next call has none
        with mock.patch.object(builder.time, "time", return_value=t0 + 16 * 60):
            out = builder._out(*self.call("Bash", command="git status"))["hookSpecificOutput"]
            self.assertEqual(out["permissionDecision"], "allow")
            self.assertIn("about 14 minutes are left", out["additionalContext"])
            self.assertIn(str(note), out["additionalContext"])
            log_lines = (self.run / builder.LOG).read_text(encoding="utf-8").splitlines()
            self.assertEqual(sum(1 for ln in log_lines if " time warning" in ln), 1)
            out2 = builder._out(*self.call("Read", file_path=str(note)))["hookSpecificOutput"]
            self.assertEqual(out2["permissionDecision"], "allow")
            self.assertNotIn("additionalContext", out2)

        # Past limit (31 min): Bash and non-note edits refused with wrap-up text; reads, note edit, and handback (ignoring report_held) allowed
        with mock.patch.object(builder.time, "time", return_value=t0 + 31 * 60):
            v = self.call("Bash", command="git status")
            self.assertEqual(v[0], "deny")
            self.assertIn("your time limit of 30 min is up", v[1])
            self.assertEqual(self.decision("Edit", file_path=str(self.tree / "trainworld" / "app" / "a.ts")), "deny")
            self.assertEqual(self.decision("Read", file_path=str(note)), "allow")
            self.assertEqual(self.decision("Edit", file_path=str(note)), "allow")
            self.assertEqual(self.decision("Write", file_path=builder._bash_path(note)), "allow")
            with mock.patch.object(gemini_agent, "report_held", return_value="sim/ changed"):
                self.assertEqual(self.decision("SubagentHandback", message="wrapup"), "allow")

        # Past hard stop (36 min): Read and note edit denied with top-level continue: false and stopReason; SubagentHandback allowed
        with mock.patch.object(builder.time, "time", return_value=t0 + 36 * 60):
            payload = {"agent_id": "a1", "agent_type": "tw-builder", "tool_name": "Read",
                       "tool_input": {"file_path": str(note)}, "agent_transcript_path": str(self.transcript)}
            raw = self.run_hook_raw(json.dumps(payload))
            self.assertEqual(raw["hookSpecificOutput"]["permissionDecision"], "deny")
            self.assertIs(raw["continue"], False)
            self.assertIn("hard stop", raw["stopReason"])
            raw_edit = builder._out(*self.call("Edit", file_path=str(note)))
            self.assertEqual(raw_edit["hookSpecificOutput"]["permissionDecision"], "deny")
            self.assertIs(raw_edit["continue"], False)
            self.assertEqual(self.decision("SubagentHandback", message="hard stop"), "allow")

        # First call immediately after SubagentHandback allow (last line of guard.log): fresh clock, allowed
        (self.run / builder.LOG).write_text(f"{fmt(t0 + 31 * 60)} SubagentHandback allow \n", encoding="utf-8")
        with mock.patch.object(builder.time, "time", return_value=t0 + 40 * 60):
            self.assertEqual(self.decision("Bash", command="git status"), "allow")

        # Busy resumed session (>8 KB after handback): still anchored at first call after handback, warned again
        resumed_at = t0 + 40 * 60
        filler = "".join(f"{fmt(resumed_at + i)} Read allow {'x' * 120}\n" for i in range(100))
        (self.run / builder.LOG).write_text(
            f"{fmt(t0 + 31 * 60)} SubagentHandback allow \n" + filler,
            encoding="utf-8",
        )
        self.assertGreater((self.run / builder.LOG).stat().st_size, 8192)
        with mock.patch.object(builder.time, "time", return_value=resumed_at + 20 * 60):
            out = builder._out(*self.call("Bash", command="git status"))["hookSpecificOutput"]
            self.assertEqual(out["permissionDecision"], "allow")
            self.assertIn("about 10 minutes are left", out["additionalContext"])
        with mock.patch.object(builder.time, "time", return_value=resumed_at + 31 * 60):
            self.assertEqual(self.decision("Bash", command="git status"), "deny")

    def test_agent_file_matches_the_worker_rules(self):
        text = AGENT_FILE.read_text(encoding="utf-8")
        head, body = text.split("\n---\n", 1)
        tools = re.search(r"^disallowedTools: (.*)$", head, re.M).group(1)
        self.assertEqual([t.strip() for t in tools.split(",")], claude_agent.DISALLOWED_TOOLS)
        self.assertIn(claude_agent.SYSTEM_PROMPT, body)
        self.assertRegex(head, r"trainworld/tools/builder\.py hook\"\n *timeout: \d+\n *onFailure: block")
        self.assertRegex(head, rf"(?m)^name: {builder.AGENT_TYPE}$")


if __name__ == "__main__":
    unittest.main()
