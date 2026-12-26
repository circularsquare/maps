"""Unit tests for close_check.py, the done / not done check before archiving (T-5851), with fake reviewers.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_close_check.py
"""
import hashlib
import json
import os
import subprocess
import sys
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import testroot  # noqa: E402
import asks  # noqa: E402
import close_check  # noqa: E402
import gemini_agent  # noqa: E402
import reports  # noqa: E402
import tasks  # noqa: E402

TASKS_MD = (
    "# Tasks\n\n## Interface\n\n"
    "- T-7 [P2] {L:checks} Some task\n  - Context: x.\n  - Goal: The thing works.\n"
    "- T-8 [P2] {L:checks} The y half\n  - Context: split.\n  - Goal: Finish the y half.\n"
)
ARCHIVE_MD = "# Archive\n\n" + tasks.ARCHIVE_ANCHOR + "\n"


def answering(text, log):
    def run(brief, patch, out):
        log.append((brief, patch, out))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(f"Evidence.\n\n{text}\n", encoding="utf-8")
    return run


def failing(log):
    def run(brief, patch, out):
        log.append((brief, patch, out))
        return "exit 1: quota"
    return run


class CloseCheck(unittest.TestCase):
    def setUp(self):
        self.tw = testroot.make(self)
        self.maps = self.tw.parent
        (self.tw / "TASKS.md").write_text(TASKS_MD, encoding="utf-8")
        (self.tw / "ARCHIVE.md").write_text(ARCHIVE_MD, encoding="utf-8")
        self.r = tasks.Root(str(self.tw))
        self.tree = self.maps / ".tw-trees" / "t7"
        game = self.tree / "trainworld" / "app" / "src" / "game"
        game.mkdir(parents=True)
        (self.tree / "trainworld" / "a.py").write_text("x = 1\n", encoding="utf-8")
        (game / "registry.json").write_text("{}", encoding="utf-8")
        self.git("init", "-q", "-b", "master")
        self.git("add", ".")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
        (self.tree / "trainworld" / "a.py").write_text("x = 2\n", encoding="utf-8")
        (self.tree / "trainworld" / "new.py").write_text("y = 1\n", encoding="utf-8")
        (game / "registry.json").write_text('{"copied": 1}\n', encoding="utf-8")
        copies = {"trainworld/app/src/game/registry.json": hashlib.sha256((game / "registry.json").read_bytes()).hexdigest()}
        (self.tree / ".git/tw-copied-game-json.json").write_text(json.dumps(copies))
        (self.tree / "trainworld" / "notes").mkdir()
        (self.tree / "trainworld" / "notes" / "T-7.md").write_text("# T-7\n", encoding="utf-8")
        self.log = []

    def git(self, *args, env=None):
        subprocess.run(["git", "-C", str(self.tree), *args], check=True, capture_output=True, env=env,
                       creationflags=close_check.CREATE_NO_WINDOW)

    def commit(self, msg, iso_time):
        env = dict(os.environ, GIT_AUTHOR_DATE=iso_time, GIT_COMMITTER_DATE=iso_time)
        self.git("add", ".")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg, env=env)

    def check(self, reviewers=None, rest=None, skip=None, notes=None, goal_ok=None, **kwargs):
        return close_check.check(self.r, "T-7", str(self.tree), notes=notes, rest=rest, skip=skip, reviewers=reviewers,
                                 maps=str(self.maps), today=date(2026, 12, 8), goal_ok=goal_ok, **kwargs)

    def test_result_reports_readiness_then_printed_answer_or_early_exit(self):
        result = self.maps / "close-result.json"

        def run(brief, patch, out):
            self.assertEqual(json.loads(result.read_text()), {"state": "asking"})
            answering(answer, self.log)(brief, patch, out)

        for answer, args, expected in [
            ("done", [], 0), ("not done: missing link", [], 1),
            (None, ["--skip", "test"], 0), (None, ["--goal-ok", "unanswered"], 1),
        ]:
            with mock.patch.object(close_check, "REVIEWERS", [("Neon", run)]), \
                    mock.patch.object(close_check, "write_json", wraps=close_check.write_json) as write, \
                    mock.patch("builtins.print") as printed:
                code = close_check.main(["T-7", "--tree", str(self.tree), "--result", str(result), *args])
                self.assertEqual(code, expected)
                self.assertEqual(write.call_count, 2 if answer else 1)
                self.assertEqual(json.loads(result.read_text()), {"code": code, "message": printed.call_args.args[0]})
        self.assertEqual(len(self.log), 2)

    def test_done_draft_only_covers_same_tree_and_question(self):
        draft = self.maps / "report-draft.md"
        draft.write_text("Fate: done", encoding="utf-8")
        reviewers = [("Neon", answering("done", self.log))]
        code, message = self.check(reviewers, draft=draft, builder="codex")
        self.assertEqual(code, 0)
        root = self.tree / "trainworld"
        (root / "app/src/game/registry.json").write_text("{}")
        self.assertEqual(self.check(reviewers), (0, message + " (on the worker's report; tree unchanged)"))
        self.assertEqual(len(self.log), 1)
        self.check(reviewers, rest="T-8")
        self.assertEqual(len(self.log), 2)
        (root / "a.py").write_text("x = 3\n")
        self.check(reviewers)
        self.assertEqual(len(self.log), 3)
        (root / "a.py").write_text("x = 2\n")
        (root / "extra.py").write_text("pass\n")
        self.check(reviewers)
        self.assertEqual(len(self.log), 4)

    def test_draft_skips_left_and_does_not_retry_failed_reviewer(self):
        draft = self.maps / "report-draft.md"
        reviewers = [("Neon", failing(self.log)), ("Claude Opus", answering("done", self.log))]
        with mock.patch.object(close_check, "REVIEWERS", reviewers):
            draft.write_text("Fate: done\nFate: left: tests", encoding="utf-8")
            self.assertEqual(self.check(draft=draft, builder="codex")[0], 0)
            self.assertFalse(self.log)
            draft.write_text("**Fate:** done", encoding="utf-8")
            code, msg = self.check(draft=draft, builder="codex")
            self.assertEqual(code, 2)
            self.assertIn("quota", msg)
            self.assertEqual(len(self.log), 1)

    def test_goal_trade_needs_a_recorded_answer_and_only_covers_regressions(self):
        store = asks.Store(self.tw)
        aid = "a-2026-12-16-22"
        finding = "further away: P2 station removal takes longer"
        review = [("Neon", answering(f"{finding}\nnot done: {finding}", self.log))]
        store.append(dict(event="add", id=aid))
        for bad in (aid, "a-2026-12-16-23"):
            code, msg = self.check(review, goal_ok=bad)
            self.assertEqual(code, 1)
            self.assertIn(bad, msg)
        store.append(dict(event="answer", id=aid, note="  "))
        self.assertEqual(self.check(review, goal_ok=aid)[0], 1)
        store.append(dict(event="answer", id=aid, note="I approve this trade."))
        self.assertEqual(self.check(review, goal_ok=aid), (0, f"Close check (Neon): goal trade approved: {aid}."))
        self.assertEqual(self.check(review)[0], 1)
        for verdict in ("not done: missing link", "not done: further away: none"):
            code, msg = self.check([("Neon", answering(f"{finding}\n{verdict}", self.log))], goal_ok=aid)
            self.assertEqual(code, 1)
            self.assertIn(verdict, msg)

    def test_unserved_goal_does_not_refuse_task(self):
        (self.tw / "GOALS.md").write_text("## Track\n5. Stay put.\n", encoding="utf-8")
        (self.tw / "TASKS.md").write_text(TASKS_MD.replace("{L:checks}", "{L:checks} {goal:T5}"), encoding="utf-8")
        finding = "goal T5 still untrue: edits move it; held by nobody"
        code, msg = self.check([("Neon", answering(finding + "\nfurther away: none\ndone", self.log))])
        self.assertEqual((code, msg), (0, "Close check (Neon): done. " + finding))
        text = Path(self.log[0][0]).read_text(encoding="utf-8")
        for want in ("Stay put.", "Context: x.", "Context: split.", "Finish the y half.", "goal T5 still untrue:"):
            self.assertIn(want, text)

    def test_regression_refuses_even_without_tags_or_with_rest(self):
        (self.tw / "GOALS.md").write_text("## Track\n5. Stay put.\n## Lines\n2. No gaps.\n", encoding="utf-8")
        finding = "further away: L2 edits now leave gaps"
        code, msg = self.check([("Neon", answering(finding + "\ndone", self.log))], rest="T-8")
        self.assertEqual(code, 1)
        self.assertIn("not done: " + finding, msg)
        text = Path(self.log[0][0]).read_text(encoding="utf-8")
        for want in ("Goal T5: Stay put.", "Goal L2: No gaps.", "further away:"):
            self.assertIn(want, text)

    def test_track_rules_never_refuse_or_hide_another_regression(self):
        (self.tw / "GOALS.md").write_text("## Track\n8. Fewer rules.\n9. Keep links.\n", encoding="utf-8")
        (self.tw / "TASKS.md").write_text(TASKS_MD.replace("{L:checks}", "{L:checks} {goal:T8}"), encoding="utf-8")
        finding = "further away: T8 missing turn, runs.rs#turn"
        for verdict in ("done", "not done: " + finding, "not done: Track 8 regressed", "not done: T8 grew"):
            code, msg = self.check([("Neon", answering(finding + "\n" + verdict, self.log))], rest="T-8")
            self.assertEqual((code, msg), (0, "Close check (Neon): done."))
        brief = Path(self.log[0][0]).read_text(encoding="utf-8")
        self.assertNotIn("Fewer rules.", brief)
        self.assertIn("Goal T9: Keep links.", brief)
        self.assertIn("Never refuse over track rules", brief)
        for other in ("further away: T80 lost links", "not done: missing link", "further away: T9 lost links"):
            last = "\nnot done: " + finding if other.startswith("further away:") else ""
            code, msg = self.check([("Neon", answering(f"{finding}\n{other}{last}", self.log))])
            self.assertEqual(code, 1)
            self.assertIn(other, msg)

    def test_done_writes_patch_and_brief(self):
        code, msg = self.check([("Neon", answering("**done**", self.log))])
        self.assertEqual((code, msg), (0, "Close check (Neon): done."))
        brief, patch, out = self.log[0]
        self.assertTrue(out.endswith("close-check-T-7-2026-12-08.md"))
        diff = Path(patch).read_text(encoding="utf-8")
        self.assertIn("+x = 2", diff)
        self.assertNotIn("registry.json", diff)
        text = Path(brief).read_text(encoding="utf-8")
        self.assertNotIn("further away: T8", text)
        for want in ("- T-7 [P2] {L:checks} Some task", "- Goal: The thing works.", "trainworld/new.py", patch,
                     str(self.tree / "trainworld" / "notes" / "T-7.md"), "\ndone\nnot done: <"):
            self.assertIn(want, text)

    def test_brief_keeps_worker_and_later_agent_reports_in_order(self):
        box = reports.Box(str(self.tw))

        def add(n, name, kind, text, task="T-7"):
            rec = {"id": f"r-{n}", "at": f"2026-12-08T10:00:0{n}Z", "task": task,
                   "name": name, "kind": kind, "text": text}
            box.write(rec)
            return rec

        add(1, "old", "gemini", "First attempt")
        add(2, "oldbench", "handback", "Old figures")
        add(3, "t7", "codex", "Fate: left: tests")
        box.mark_read(add(4, "b7", "handback", "Bench results"), "orch")
        add(5, "b7b", "final-text", "Follow-up figures")
        add(6, "b7b", "message", "Still running")
        add(7, "t7", "codex", "**Code written**")
        add(8, "b8", "handback", "Other task", "T-8")
        self.check([("Neon", answering("done", self.log))])
        brief = Path(self.log[0][0]).read_text(encoding="utf-8")
        self.assertEqual([line for line in brief.splitlines() if "agent-reports" in line], [
            f"Newest worker report (t7): {Path(box.dir) / 'r-3.json'}",
            f"Agent report (b7): {Path(box.readdir) / 'r-4.json'}",
            f"Agent report (b7b): {Path(box.dir) / 'r-5.json'}",
        ])
        self.assertIn("fate: left: tests", tasks.open_work(self.r, "T-7")[0])

    def test_brief_uses_read_builder_handback_after_worker_left(self):
        self.report("Fate: left: tests", kind="gemini")
        rec = self.report("Fate: done", kind="handback", name="b7", agent_type="tw-builder")
        box = reports.Box(str(self.tw))
        box.mark_read(rec, "orch")
        self.check([("Neon", answering("done", self.log))])
        brief = Path(self.log[0][0]).read_text(encoding="utf-8")
        self.assertIn(f"Newest worker report (b7): {Path(box.readdir) / 'r-2.json'}", brief)
        self.assertNotIn("r-1.json", brief)

    def test_not_done_refuses_even_with_rest(self):
        nd = answering("not done: the y half", self.log)
        code, msg = self.check([("Neon", nd)])
        self.assertEqual(code, 1)
        self.assertIn("says not done: the y half (", msg)
        self.assertIn('--left T-7 "<what is left>"', msg)
        code, msg = self.check([("Neon", nd)], rest="T-8,T-99")
        self.assertEqual(code, 1)
        self.assertIn("--rest T-8,T-99 does not hold that missing item", msg)
        brief = Path(self.log[-1][0]).read_text(encoding="utf-8")
        for want in ("Open tasks holding the rest (what they hold is not missing):",
                     "- T-8 [P2] {L:checks} The y half", "- Goal: Finish the y half.", "T-99 (not in TASKS.md)"):
            self.assertIn(want, brief)
        self.assertEqual(self.check([("Neon", answering("done", self.log))], rest="T-8"), (0, "Close check (Neon): done."))

    def test_falls_back_once_when_neon_fails_or_answers_badly(self):
        for neon in (failing(self.log), answering("VERDICT: PASS", self.log)):
            code, msg = self.check([("Neon", neon), ("Claude Opus", answering("done", self.log))])
            self.assertEqual((code, msg), (0, "Close check (Claude Opus, Neon failed): done."))
            self.assertTrue(self.log[-1][2].endswith("close-check-T-7-2026-12-08-opus.md"))

    def test_both_failing_refuses_and_skip_lands(self):
        code, msg = self.check([("Neon", failing(self.log)), ("Claude Opus", failing(self.log))])
        self.assertEqual(code, 1)
        self.assertIn("Neon: exit 1: quota; Claude Opus: exit 1: quota", msg)
        self.assertIn("--no-close-check", msg)
        self.log.clear()
        code, msg = self.check([("Neon", failing(self.log))], skip="agy down all evening")
        self.assertEqual((code, msg, self.log), (0, "Close check skipped: agy down all evening.", []))

    def test_code_written_uses_commit_and_other_model(self):
        self.git("checkout", "-q", "-b", "tw/t7")
        tree_plan = self.tree / "trainworld" / "notes" / "T-7-plan.md"
        tree_plan.write_text("# Stale plan in tree\n", encoding="utf-8")
        (self.tw / "notes").mkdir(exist_ok=True)
        master_plan = self.tw / "notes" / "T-7-plan.md"
        master_plan.write_text("# Plan\n\nCalls made mid-build: ...\n", encoding="utf-8")
        self.commit("at code written", "2026-12-08T10:00:00Z")
        (self.tree / "trainworld" / "a.py").write_text("x = 3\n", encoding="utf-8")
        reports.Box(str(self.tw)).write({"id": "r-1", "at": "2026-12-08T10:00:05Z", "name": "t7", "task": "T-7",
                                         "kind": "gemini", "text": "**Code written**\ncompiles"})
        self.assertEqual([w for w, _ in close_check.reviewers_for("gemini", True)], ["Astra", "Claude Opus"])
        self.assertEqual([w for w, _ in close_check.reviewers_for("claude", True)], ["Neon", "Claude Opus"])
        self.assertEqual([w for w, _ in close_check.reviewers_for("gemini", False)], ["Neon", "Claude Opus"])

        with mock.patch.object(close_check, "REVIEWERS_OF_GEMINI", [("Astra", answering("done", self.log))]):
            code, msg = self.check()
        self.assertEqual((code, msg), (0, "Close check (Astra): done."))
        brief = Path(self.log[0][0]).read_text(encoding="utf-8")
        after = self.maps / "artifacts" / "trainworld" / "gemini" / "close-t7-T-7-after.patch"
        self.assertIn(str(after), brief)
        self.assertIn(os.path.normpath(str(master_plan)), brief)
        self.assertNotIn(os.path.normpath(str(tree_plan)), brief)
        self.assertIn("calls made mid-build sit at its top", brief)
        self.assertIn("new special case, a changed rule, or something the plan did not have", brief)
        after_diff = after.read_text(encoding="utf-8")
        self.assertIn("+x = 3", after_diff)
        self.assertNotIn("+x = 1", after_diff)

        draft = self.maps / "report-draft.md"
        draft.write_text("Fate: done", encoding="utf-8")
        reports.Box(str(self.tw)).write({"id": "r-2", "at": "2026-12-08T10:01:00Z", "name": "other", "task": "T-7",
                                         "kind": "codex", "text": "Old report"})
        reports.Box(str(self.tw)).write({"id": "r-3", "at": "2026-12-08T10:02:00Z", "name": "later", "task": "T-7",
                                         "kind": "review", "text": "Later report"})
        self.log.clear()
        reviewers = [("Astra", answering("not done: new rule", self.log)), ("Claude Opus", failing(self.log))]
        with mock.patch.object(close_check, "REVIEWERS_OF_GEMINI", reviewers):
            self.assertEqual(self.check(draft=draft, builder="gemini"),
                             (1, "T-7: the close check (Astra) on the draft says not done: new rule"))
        self.assertEqual(len(self.log), 1)
        for path in self.log[0]:
            self.assertTrue(Path(path).stem.endswith("-draft"), path)
        brief = Path(self.log[0][0]).read_text(encoding="utf-8")
        self.assertIn(f"Newest worker report (draft): {draft}", brief)
        self.assertNotIn("Agent report (", brief)
        draft_after = after.with_name("close-t7-T-7-after-draft.patch")
        self.assertIn(str(draft_after), brief)
        self.assertEqual(draft_after.read_text(encoding="utf-8"), after_diff)

    def test_brief_names_only_masters_plan(self):
        (self.tw / "notes").mkdir(exist_ok=True)
        master_plan = self.tw / "notes" / "T-7-plan.md"
        master_plan.write_text("# Master plan\n", encoding="utf-8")
        tree_plan = self.tree / "trainworld" / "notes" / "T-7-plan.md"
        tree_plan.write_text("# Stale tree plan\n", encoding="utf-8")
        master_shared = self.tw / "notes" / "T-9-plan.md"
        master_shared.write_text("# Shared master plan\n", encoding="utf-8")
        tree_shared = self.tree / "trainworld" / "notes" / "T-9-plan.md"
        tree_shared.write_text("# Stale shared tree plan\n", encoding="utf-8")
        code, msg = self.check([("Neon", answering("done", self.log))], notes="notes/T-9-plan.md")
        self.assertEqual((code, msg), (0, "Close check (Neon): done."))
        brief = Path(self.log[0][0]).read_text(encoding="utf-8")
        self.assertIn(os.path.normpath(str(master_plan)), brief)
        self.assertIn(os.path.normpath(str(master_shared)), brief)
        self.assertNotIn(os.path.normpath(str(tree_plan)), brief)
        self.assertNotIn(os.path.normpath(str(tree_shared)), brief)
        self.assertIn("calls made mid-build sit at its top", brief)

    def test_code_written_uncommitted_uses_review_patch_and_fallback_name(self):
        rev_dir = self.maps / "artifacts" / "trainworld" / "claude-reviews"
        rev_dir.mkdir(parents=True)
        rev_patch = rev_dir / "diff-t7-20261208-100100.patch"
        rev_patch.write_text("diff --git a/trainworld/a.py b/trainworld/a.py\n", encoding="utf-8")
        reports.Box(str(self.tw)).write({"id": "r-1", "at": "2026-12-08T10:00:00Z", "name": "t7", "task": "T-7",
                                         "kind": "gemini", "text": "Code written\ncompiles"})
        code, msg = self.check([("Claude Opus", failing(self.log)), ("Neon", answering("done", self.log))])
        self.assertEqual((code, msg), (0, "Close check (Neon, Claude Opus failed): done."))
        brief = Path(self.log[0][0]).read_text(encoding="utf-8")
        self.assertIn(str(rev_patch), brief)

    def test_code_written_review_file_mtime_against_log(self):
        self.git("checkout", "-q", "-b", "tw/t7")
        self.commit("at code written", "2026-12-08T10:00:00Z")
        (self.tree / "trainworld" / "a.py").write_text("x = 4\n", encoding="utf-8")
        rev_dir = self.maps / "artifacts" / "trainworld" / "claude-reviews"
        rev_dir.mkdir(parents=True)
        cw_md = rev_dir / "t7-code-written.md"
        cw_md.write_text("VERDICT: PASS\n", encoding="utf-8")
        ts = datetime(2026, 12, 8, 10, 5, 0, tzinfo=timezone.utc).timestamp()
        os.utime(cw_md, (ts, ts))
        builder, rev, patch = close_check.code_written_info(self.r, "T-7", str(self.tree), str(self.maps))
        self.assertEqual(builder, "gemini")
        self.assertTrue(rev)
        self.assertIsNone(patch)


    def test_review_command_defaults_to_task_tree_and_holds(self):
        rec = self.report()
        with mock.patch.object(close_check.run_history, "busy_trees", return_value={}), \
                mock.patch.object(close_check, "run_tool") as run, mock.patch("builtins.print") as printed:
            def respond(script, args):
                self.assertEqual(script, "codex_audit.py")
                text = args[args.index("--brief") + 1].read_text(encoding="utf-8")
                self.assertIn(str(self.tree), text)
                self.assertIn("Check saves", text)
                args[args.index("--out") + 1].write_text("VERDICT: PASS")

            run.side_effect = respond
            code = close_check.main(["T-7", "--review", "--ask", "Check saves", "--hold", "--reviewer", "astra"])
            self.assertEqual(code, 0)
            self.assertIn("Held", printed.call_args.args[0])
            run.assert_called_once()
        self.assertEqual(reports.Box(str(self.tw)).unread(), [rec])

    def report(self, text="Code written", kind="codex", **fields):
        box = reports.Box(str(self.tw))
        n = len(box.all()) + 1
        rec = {"id": f"r-{n}", "at": f"2026-12-08T10:00:{n:02d}Z", "task": "T-7", "name": "worker",
               "kind": kind, "text": text, **fields}
        box.write(rec)
        return rec

    def review(self, answer="VERDICT: PASS", resume_error=None, busy=None, together=None, **options):
        def run(script, args):
            self.log.append((script, args))
            if script.endswith("_agent.py"):
                return resume_error
            if together:
                together.wait(timeout=10)
            dest = Path(args[args.index("--out") + 1])
            if "helium" in args:
                if "readers" in dest.name and not together:
                    return "quota"
                dest.write_text("Finding")
            elif answer is None:
                return "no quota"
            else:
                dest.write_text(answer, encoding="utf-8")

        self.log.clear()
        with mock.patch.object(close_check.run_history, "busy_trees", return_value=busy or {}), \
                mock.patch.object(close_check, "run_tool", side_effect=run):
            return close_check.review(self.r, "T-7", self.tree, **options)

    def test_refusals_before_review(self):
        def refused(why, **options):
            code, msg = self.review(**options)
            self.assertEqual(code, 2)
            self.assertTrue(msg.startswith("Not reviewed: "), msg)
            self.assertIn(why, msg)
            self.assertEqual(self.log, [])

        self.assertEqual(close_check.review(self.r, "T-7", self.tree / "missing")[0], 2)
        refused("wait", busy={"t7": "live"})
        self.report(kind="handback", agent_type="tw-planner")
        refused("no builder")
        with mock.patch.object(reports, "file_asks"):
            self.report("Done\nAsk Anita: Choose which one?")
        refused("Ask Anita")
        self.report("Done\nFate: left: still broken")
        refused("left")
        code, msg = self.review(ask="Inspect", hold=True)
        self.assertEqual(code, 0)
        self.assertNotIn("ready", msg)
        self.report("Done\nFate: done")
        (self.tree / "trainworld/notes/T-7.md").write_text("## Not done\nMore work")
        refused("Not done")
        self.report()
        self.assertIn("no review due", self.review()[1])
        self.assertFalse(self.log)

    def test_reviewers_skip_bench_and_planner(self):
        (self.tree / "trainworld/app/new.ts").write_text("export {}")
        close_check.run_history.record_launch(str(self.tw), "measure", ["T-7"], "t7", bench_only="speed")
        for model, kind, script in (("neon", "gemini", "claude"), ("helium", "gemini", "claude"),
                                    ("astra", "codex", "gemini"), ("opus", "claude", "gemini"),
                                    (None, "gemini", "claude"), (None, "codex", "gemini")):
            self.report(kind=kind, model=model)
            self.report(kind="gemini", name="measure")
            self.report(kind="final-text", agent_type="tw-planner")
            self.assertEqual(self.review(hold=True)[0], 0)
            self.assertEqual([s for s, _ in self.log], [script + "_audit.py"])
        self.review(hold=True, reviewer="astra")
        self.assertEqual(self.log[0][0], "codex_audit.py")

    def test_independent_reads_join_a_pass_before_one_resume(self):
        from threading import Barrier
        sim = self.tree / "trainworld/sim"
        sim.mkdir()
        (sim / "new.rs").write_text("fn new() {}")
        self.report()
        code, msg = self.review(together=Barrier(3))
        self.assertEqual(code, 0, msg)
        self.assertEqual(len(self.log), 4)
        note = self.log[-1][1][-1]
        for path in ("helium-leftovers.md", "helium-readers.md", msg.split("Review: ")[-1]):
            self.assertIn(path, note)

    def test_code_written_diff_and_suite_permission(self):
        self.git("checkout", "-q", "-b", "tw/t7")
        game = self.tree / "trainworld/app/src/game"
        (game / "zone-names.json").write_text("{}")
        self.commit("before review", "2026-12-08T09:00:00Z")
        (game / "zone-names.json").write_text('{"edited": 2}')
        sim = self.tree / "trainworld/sim"
        sim.mkdir()
        (sim / "new.rs").write_text("fn new() {}")
        self.report(kind="gemini")
        close_check.run_history.record_launch(str(self.tw), "worker", ["T-7"], "t7", diagnosis="retry after a wrong premise")

        def pending():
            return close_check.twpaths.WORKER_REVIEW in gemini_agent.worker_env(self.maps / "run", self.tree, task="T-7")

        self.assertTrue(pending())
        code, msg = self.review("1. Missed reader\nVERDICT: FIX 1\nEND OF ANSWER")
        self.assertEqual(code, 0)
        self.assertIn("Helium readers failed", msg)
        self.assertIn("1. Missed reader", msg)
        self.assertCountEqual([s for s, _ in self.log[:-1]], ["gemini_audit.py"] * 2 + ["claude_audit.py"])
        self.assertEqual(self.log[-1][0], "gemini_agent.py")
        self.assertIn("helium-leftovers.md", self.log[-1][1][-1])
        args = dict(self.log)["claude_audit.py"]
        patch = args[args.index("--diff") + 1]
        diff = patch.read_text(encoding="utf-8")
        self.assertIn("+x = 2", diff)
        self.assertIn("edited", diff)
        self.assertNotIn("registry.json", diff)
        brief = args[args.index("--brief") + 1].read_text(encoding="utf-8")
        self.assertNotIn("helium-leftovers.md", brief)
        for want in ("new.rs", str(patch), "readers list"):
            self.assertIn(want, brief)
        self.assertEqual(close_check.code_written_info(self.r, "T-7", self.tree, self.maps), ("gemini", None, str(patch)))
        self.assertFalse(pending())
        self.assertEqual(reports.Box(str(self.tw)).unread(), [])
        self.report("Fate: done")
        self.assertIn("already reviewed", self.review()[1])
        self.assertEqual(self.log, [])
        self.assertIn("ready for finish", self.review(ask="Check saves")[1])
        self.assertEqual(len(self.log), 1)
        self.assertEqual(len(reports.Box(str(self.tw)).unread()), 1)
        self.assertEqual(close_check.code_written_info(self.r, "T-7", self.tree, self.maps)[2], str(patch))
        with mock.patch.object(close_check.run_history, "iso_epoch", return_value=10**10):
            self.assertTrue(pending())

    def test_any_finished_read_unlocks_testing_but_only_code_written_skips_final_review(self):
        self.report("Fate: done")
        self.review("No verdict", ask="Check")
        self.assertTrue(close_check.review_pending(self.tw, "T-7", "t7", any_stage=True))
        self.review("VERDICT: FIX 1 PLAN CHANGE: formula", ask="Check")
        self.assertFalse(close_check.review_pending(self.tw, "T-7", "t7", any_stage=True))
        self.assertTrue(close_check.review_pending(self.tw, "T-7", "t7"))

    def test_unfinished_answers_and_plan_changes_never_send(self):
        rec = self.report()
        for answer, why in ((None, "quota"), ("PASS", "No final"), ("VERDICT: PASS\nunfinished", "No final"),
                            ("VERDICT: FAIL - redo simpler", "No final"), ("VERDICT: FIX items", "No final"),
                            ("**1. PLAN CHANGE:** switch rule\nVERDICT: FIX 1", "switch rule"),
                            ("**PLAN CHANGE:** formula\nVERDICT: PASS", "formula"),
                            ("VERDICT: FIX 1 PLAN CHANGE: refusal", "refusal")):
            code, msg = self.review(answer, ask="Read it")
            self.assertNotEqual(code, 0)
            self.assertIn(why, msg)
            self.assertEqual(len(self.log), 1)
        self.assertEqual(self.review(ask="Check", resume_error="held")[0], 2)
        self.assertEqual(reports.Box(str(self.tw)).unread(), [rec])
        code, msg = self.review("No plan change: needed\n**PLAN CHANGE:** none\nVERDICT: PASS", ask="Check")
        self.assertEqual(code, 0)
        self.assertIn("finish", msg)
        self.assertIn(msg.split("Review: ")[-1], self.log[-1][1][-1])
        self.assertFalse(reports.Box(str(self.tw)).unread())

    def test_not_a_plan_change_sends_findings(self):
        self.report()
        code, msg = self.review(
            "- **Not a plan change:** the 13:44 call already says a run that meets a two-way run at an "
            "all-single junction stays automatic.\nVERDICT: FIX 1", ask="Check")
        self.assertEqual(code, 0)
        self.assertIn("check findings", msg)
        self.assertEqual(self.log[-1][0], "codex_agent.py")
        self.assertFalse(reports.Box(str(self.tw)).unread())

    def test_review_brief_asks_about_hasty_patches(self):
        (self.tree / "trainworld/app/new.ts").write_text("export {}")
        self.report(kind="codex")
        code, msg = self.review("1. PATCH: added a guard; cause is stale flag; store it once.\nVERDICT: FIX 1")
        self.assertEqual(code, 0)
        brief = self.log[0][1][self.log[0][1].index("--brief") + 1].read_text(encoding="utf-8")
        self.assertIn(
            "For each fix in the change, ask whether it treats the place a fault showed "
            "(one more case, guard, flag or branch) instead of its cause; if so, start that "
            "finding with PATCH:, name the cause, and the one rule or stored fact that would remove it.",
            brief,
        )
        self.assertIn("1. PATCH: added a guard", msg)
        self.assertEqual(self.log[-1][0], "codex_agent.py")

    def test_final_fix_and_manual_builder(self):
        self.report("Fate: done", kind="claude")
        self.review("1. fix\n2. check\nVERDICT: FIX 1, 2", ask="Check")
        self.assertEqual(self.log[-1][0], "claude_agent.py")
        self.assertFalse(reports.Box(str(self.tw)).unread())
        for kind in ("handback", "final-text"):
            self.report(kind=kind, agent_type="tw-builder")
            with mock.patch("brief.closing_lines", return_value=["Run tests"]):
                code, msg = self.review(ask="Check")
            self.assertEqual(code, 0)
            self.assertIn("Send to the builder", msg)
            self.assertIn("Run tests", msg)
            self.assertEqual(len(self.log), 1)
        self.assertEqual(len(reports.Box(str(self.tw)).unread()), 2)


if __name__ == "__main__":
    unittest.main()
