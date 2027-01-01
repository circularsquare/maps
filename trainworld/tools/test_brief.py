"""Tests for brief.py's line-limit warning (T-5552), closing steps and what it collects by task id (T-5845).

Run from the maps root:
    venv\Scripts\python.exe -m unittest trainworld/tools/test_brief.py
"""
import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brief  # noqa: E402
import gemini_agent  # noqa: E402
import tasks  # noqa: E402
import testroot  # noqa: E402

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

ROOT = os.path.dirname(HERE)


class FiledUnderTheId(unittest.TestCase):
    """Everything filed about a task reaches the brief by its id (T-5845)."""

    def setUp(self):
        self.root = testroot.make(self)
        self.art = self.root.parent / "artifacts" / "trainworld"
        self.write("TASKS.md", "# Tasks\n\n- T-100 [P1] {L:checks} {after:T-90} The task\n  - Context: see notes/T-80-plan.md\n"
                               "- T-1000 [P1] Another\n")

    def write(self, rel, body, base=None):
        p = (base or self.root) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
        return p

    def brief(self, kind="tooling", her_words=None):
        a = argparse.Namespace(task="T-100", kind=kind, model="m", tree="t100", decisions=None,
                               her_words=her_words, invariant=False, todo=None)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            out = brief.build(a, str(self.root))
        return out, err.getvalue()

    def test_rust_plan_name_is_ignored_and_refused_path_is_missing(self):
        root = tasks.Root(str(self.root))
        plan = self.write("notes/T-100-plan.md", "")
        self.assertEqual(tasks.plan_path(root, "T-100", "Context: Plan::new()"), str(plan))
        with mock.patch.object(tasks.Path, "exists", side_effect=OSError("invalid path")):
            with self.assertRaisesRegex(tasks.PlanError, "not found in the project"):
                tasks.plan_path(root, "T-100", "Plan: notes/bad?.md")

    def test_resume_and_brief_share_the_closing_steps(self):
        rows = [{"label": "gates", "when": "always", "why": "every landing", "worker": ["node gates"]},
                {"label": "rust tests", "when": "sim changed", "why": "", "worker": ["python test"]}]
        a = SimpleNamespace(tree="t100", task="T-100", note="continue", timeout=30)
        with mock.patch.object(brief, "subprocess") as child:
            child.run.return_value = subprocess.CompletedProcess([], 0, json.dumps(rows))
            out, _ = self.brief()
            resume = gemini_agent.resume_prompt(a, "", {})
            diagnosis = gemini_agent.resume_prompt(a, "", {"diagnosis": {}})
        closing = resume[resume.index("Before you report,"):]
        self.assertIn(closing, out)
        self.assertIn("now (every landing): node gates", closing)
        self.assertIn("if sim changed: python test", closing)
        self.assertNotIn("--change", out)
        self.assertNotIn(closing, diagnosis)

    def test_server_work_requires_a_separate_task(self):
        self.write("notes/T-100-plan.md", "## Production files\ntrainworld/board/board.js\n"
                   r"- `C:\Users\anita\projects\shonei-server\trainworld_playtime.go#ptPlay`" "\n"
                   "## Production files (docs)\n../shonei-server/docs/trainworld-api.md\n")
        with self.assertRaises(SystemExit) as refusal:
            self.brief()
        why = str(refusal.exception)
        self.assertIn("shonei-server/trainworld_playtime.go", why)
        self.assertIn("shonei-server/docs/trainworld-api.md", why)
        self.assertIn("own task", why)
        self.assertNotIn("board.js", why)
        root = tasks.Root(str(self.root))
        with mock.patch.object(tasks, "overlap_refusal", return_value=""):
            for trivial in (None, "small"):
                self.assertEqual(tasks.launch_refusal(root, ["T-100"], "t100", [], trivial=trivial),
                                 [("plan", f"Not launched: {why}")])
            for mode in ("review", "bench"):
                self.assertFalse(tasks.launch_refusal(root, ["T-100"], "t100", [], readonly=mode))

    def test_server_reference_outside_production_files_is_allowed(self):
        self.write("notes/T-100-plan.md", "## Production files\nboard/board.js\n## Context\nshonei-server/api.go\n")
        self.assertIn("draft plan", self.brief()[0])

    def test_goal_sentence_in_brief(self):
        self.write("GOALS.md", "## Track\n5. Stay put.\n")
        self.write("TASKS.md", "- T-100 [P1] {L:checks} {goal:T5} The task\n  - Context: Her words.\n")
        out, _ = self.brief()
        self.assertIn("Serves goal T5: Stay put.", out)
        self.assertIn("what of T5 is still untrue", out)

    def test_nothing_filed_nothing_added(self):
        out, err = self.brief()
        for absent in ("Plan:", "Other plans", "Earlier findings", "repeat ask", "Her words", "Edit time"):
            self.assertNotIn(absent, out)
        self.assertEqual(err, "")
        with self.assertRaisesRegex(tasks.PlanError, "Production files"):
            brief.production_files(str(self.root), "T-100", [])

    def test_model_names_on_board_and_worker(self):
        for name, tool, expected in (
            ("astra", "codex_agent.py start", "gpt-6.3-astra"),
            ("neon", "gemini_agent.py start", "gemini-4-neon-medium"),
            ("carbon", "gemini_agent.py start", "gemini-4-carbon-medium"),
            ("hydrogen", "gemini_agent.py start", "gemini-4-hydrogen-medium"),
            ("gemini-4-carbon-high", "gemini_agent.py start", "gemini-4-carbon-high"),
            ("opus", "builder.py new", "opus"),
            ("sonnet", "builder.py new", "sonnet"),
            ("fable", "builder.py new", "fable"),
            ("claude-fable-5-2", "builder.py new", "fable"),
        ):
            with self.subTest(name=name):
                a = argparse.Namespace(task="T-100", tree="t100", model=brief.worker_models.worker_model(name),
                                       trivial=None, diagnosis=None, her_ok=None, anita_ok=None, kind="tooling")
                with mock.patch.object(brief, "command", return_value=SimpleNamespace(returncode=0, stdout="Agent call")) as cmd, \
                        contextlib.redirect_stdout(io.StringIO()) as output:
                    brief.start(a, "b.md", [])
                launch, start = [call.args for call in cmd.call_args_list]
                self.assertEqual(launch[-2:], ("--model", expected))
                self.assertEqual(start[:3], (*tool.split(), "t100"))
                self.assertEqual(start[start.index("--model") + 1], expected)
                if tool.startswith("builder"):
                    self.assertIn("Agent call", output.getvalue())

    def test_vite_line_only_for_claude_builders(self):
        for model, expect in (("opus", True), ("sonnet", True), ("gpt-6.3-astra", False), ("gemini-4-neon-medium", False)):
            a = argparse.Namespace(task="T-100", kind="tooling", model=model, tree="t100",
                                   decisions=None, her_words=None, invariant=False, todo=None)
            out = brief.build(a, str(self.root))
            if expect:
                self.assertIn("Vite port 6100: node trainworld/checks/dev-nowatch.mjs 6100.", out, model)
                self.assertIn("Stop your Vite", out, model)
            else:
                self.assertNotIn("dev-nowatch.mjs", out, model)
                self.assertNotIn("Stop your Vite", out, model)

    def test_only_a_claude_builder_is_told_the_rules_load_by_themselves(self):
        for model, builder in (("opus", True), ("gpt-6.3-astra", False), ("gemini-4-neon-medium", False)):
            a = argparse.Namespace(task="T-100", kind="tooling", model=model, tree="t100",
                                   decisions=None, her_words=None, invariant=False, todo=None)
            out = brief.build(a, str(self.root))
            self.assertEqual("It loads by itself" in out, builder, model)
            self.assertEqual("Read trainworld/CLAUDE.md first" in out, not builder, model)

    def test_draft_plan_proof_fits_the_budget(self):
        self.write("notes/T-100-plan.md", "Proof: count nodes and run a Node test.\n")
        out, _ = self.brief()
        self.assertIn("allows every count, Node test and Rust test your plan names", out)
        self.assertIn("uses the plan's number of game runs if specified", out)
        self.assertIn("Work allowed by the budget rule above is no disagreement", out)
        self.assertNotIn("Add no measuring beyond it", out)

    def test_plan_approved_only_with_a_passing_check(self):
        plan = self.write("notes/T-100-plan.md", "plan")
        with self.assertRaisesRegex(tasks.PlanError, "Production files"):
            brief.production_files(str(self.root), "T-100", [str(plan)])
        out, err = self.brief()
        self.assertIn(f"Plan: {brief.master_path(plan)} is a draft plan", out)
        check = self.write("notes/T-100-check.md", "VERDICT: simpler exists: one file\n")
        self.assertIn(f"no passing check in {brief.master_path(check)}", out)
        self.assertIn("T-100's plan has no passing check", err)
        self.assertIn("draft plan", self.brief()[0])
        self.write("notes/T-100-check.md", "# Check\nVERDICT: simplest\nedit time ok\n")
        out, err = self.brief()
        self.assertIn(f"Plan: {brief.master_path(plan)} is approved and newer than the task text.", out)
        self.assertIn("take the route that keeps the settled parts", out)
        self.assertIn(f"Fix every gap its check lists ({brief.master_path(check)})", out)
        self.assertEqual(err, "")

    def test_named_plan_owns_check_launch_and_calls(self):
        self.write("TASKS.md", "- T-100 [P1] The task\n  - Other: Plan: notes/T-100-plan4.md.\n")
        old = self.write("notes/T-100-plan.md", "dropped")
        self.write("notes/T-100-check.md", "VERDICT: simplest")
        plan = self.write("notes/T-100-plan4.md", "# Current\n")
        root = tasks.Root(str(self.root))
        self.assertIn("draft plan", self.brief()[0])
        self.assertIn("not checked", tasks.plan_problem(root, "T-100"))
        check = self.write("notes/T-100-plan4-check.md", "VERDICT: simplest")
        out, err = self.brief()
        self.assertIn(f"Plan: {brief.master_path(plan)} is approved", out)
        self.assertIn(f"Fix every gap its check lists ({brief.master_path(check)})", out)
        self.assertIn(f"notes: {brief.master_path(plan)}.", out)
        self.assertNotIn("T-100-plan.md", out)
        self.assertIn("node trainworld/checks/agent-tree.mjs continue t100", out)
        self.assertEqual(err, "")
        self.assertEqual(tasks.plan_files(root, "T-100", tasks.task_block(root, "T-100")), [str(plan), str(check)])
        with mock.patch.object(tasks, "git_out", return_value="test"):
            tasks.add_plan_call(root, "T-100", "call", "message")
        self.assertIn("call", plan.read_text(encoding="utf-8"))
        self.assertEqual(old.read_text(encoding="utf-8"), "dropped")

    def test_ambiguous_and_missing_plan_never_fall_back(self):
        old = self.write("notes/T-100-plan.md", "dropped")
        self.write("notes/T-100-design3.md", "design")
        self.write("notes/T-100-plan4.md", "plan")
        root = tasks.Root(str(self.root))
        with self.assertRaises(SystemExit) as refusal:
            self.brief()
        for name in ("T-100-design3.md", "T-100-plan.md", "T-100-plan4.md", "Plan: <path>"):
            self.assertIn(name, str(refusal.exception))
        self.assertIn("multiple plans", tasks.add_plan_call(root, "T-100", "call", "message"))
        self.assertEqual(old.read_text(encoding="utf-8"), "dropped")
        self.write("TASKS.md", "- T-100 [P1] The task\n  - Other: Plan: notes/missing.md\n")
        with self.assertRaisesRegex(SystemExit, "missing.md not found"):
            self.brief()

    def test_shared_plans_follow_their_tasks_and_skip_ambiguity(self):
        self.write("TASKS.md", "- T-100 [P1] {after:T-90} See notes/T-80-plan.md\n"
                               "- T-80 [P1] Shared\n  - Other: Plan: notes/T-80-plan4.md\n")
        for name in ("T-80-plan", "T-80-plan4", "T-90-plan", "T-90-design"):
            self.write(f"notes/{name}.md", "plan")
        out, err = self.brief()
        self.assertIn(f"{brief.master_path(self.root / 'notes/T-80-plan4.md')} (draft plan)", out)
        self.assertNotIn("trainworld/notes/T-90-plan.md", out)
        self.assertIn("omitting shared plan: T-90", err)

    def test_names_plans_the_entry_mentions_and_its_after_tasks(self):
        self.write("notes/T-80-plan.md", "plan")
        self.write("notes/T-90-plan.md", "plan")
        self.write("notes/T-90-check.md", "VERDICT: simplest")
        out, err = self.brief()
        self.assertIn(f"Other plans this task shares or follows (read what touches it): "
                      f"{brief.master_path(self.root / 'notes/T-80-plan.md')} (draft plan), "
                      f"{brief.master_path(self.root / 'notes/T-90-plan.md')} (approved).", out)
        self.assertIn("T-80's plan has no passing check", err)
        self.assertNotIn("T-90's plan", err)

    def test_stale_tree_copy_still_points_to_masters_plan(self):
        tree_tw = self.root.parent / ".tw-trees" / "t100" / "trainworld"
        master_plan = self.write("notes/T-100-plan.md", "# Rewrite 6\n")
        master_check = self.write("notes/T-100-check.md", "VERDICT: simplest\n")
        master_shared = self.write("notes/T-80-plan.md", "# Master shared\n")
        stale_plan = self.write("notes/T-100-plan.md", "# Rewrite 4\n", base=tree_tw)
        stale_check = self.write("notes/T-100-check.md", "VERDICT: simpler exists\n", base=tree_tw)
        stale_shared = self.write("notes/T-80-plan.md", "# Stale shared\n", base=tree_tw)
        self.write("notes/T-80-check.md", "VERDICT: simplest\n", base=tree_tw)
        with mock.patch.object(brief, "closing_lines", return_value=[]):
            out, err = self.brief()
        for expected in (master_plan, master_check, master_shared):
            self.assertIn(brief.master_path(expected), out)
        for stale in (stale_plan, stale_check, stale_shared):
            self.assertNotIn(brief.master_path(stale), out)
        self.assertNotRegex(out, r"(?<!/)trainworld/notes/T-(?:100|80)-plan\.md")
        self.assertNotRegex(out, r"(?<!/)trainworld/notes/T-100-check\.md")
        self.assertIn(f"Grep {brief.master_path(self.root / 'TASKS.md')} for T-100", out)
        self.assertIn(f"Any other notes/ file named here or in TASKS.md is master's: read it under "
                      f"{brief.master_path(self.root / 'notes')}/. Only your own notes/T-100.md is in your tree.", out)
        self.assertIn("is approved and newer than the task text.", out)
        self.assertIn(f"{brief.master_path(master_shared)} (draft plan)", out)
        self.assertIn("T-80's plan has no passing check", err)
        self.assertNotIn("T-100's plan", err)

        # Fallback refs (like T-7376, T-7414) use master's path instead of being dropped or relative.
        for ref in ("notes/T-99-build-plan.md", "notes/plan-0.5.0.6.md"):
            self.write("TASKS.md", f"- T-100 [P1] The task\n  - Other: Whole design: {ref}.\n")
            fallback = self.write(ref, "# Master fallback\n")
            with mock.patch.object(brief, "closing_lines", return_value=[]):
                out3, _ = self.brief()
            self.assertIn(f"notes: {brief.master_path(fallback)}.", out3)
            self.assertNotIn(f"notes: {ref}", out3)

        # Design plans named in Other: Plan: (like T-7229) and shared -design*.md plans use master's path.
        self.write("TASKS.md", "- T-100 [P2] The task\n  - Context: see notes/T-70-design2.md\n"
                               "  - Other: Plan: notes/T-100-design2.md; landing 1 was T-90\n")
        design_plan = self.write("notes/T-100-design2.md", "# Design 2\n")
        design_check = self.write("notes/T-100-design2-check.md", "VERDICT: simplest\n")
        shared_design = self.write("notes/T-70-design2.md", "# Shared design 2\n")
        stale_design = self.write("notes/T-100-design2.md", "# Stale design\n", base=tree_tw)
        with mock.patch.object(brief, "closing_lines", return_value=[]):
            out2, err2 = self.brief()
        for expected in (design_plan, design_check, shared_design):
            self.assertIn(brief.master_path(expected), out2)
        self.assertNotIn(brief.master_path(stale_design), out2)
        self.assertIn(f"notes: {brief.master_path(design_plan)}.", out2)
        self.assertNotRegex(out2, r"(?<!/)trainworld/notes/T-(?:100|70)-design2\.md")
        self.assertIn("T-70's plan has no passing check", err2)

    def test_earlier_findings_newest_first_capped_with_their_verdicts(self):
        for i in range(7):
            p = self.write(f"review/t100-diag-{i}.md", f"# diag\nVERDICT: FAIL {i}\n", self.art)
            os.utime(p, (1000 + i, 1000 + i))
        os.utime(self.write("gemini/t100-review-2026.md", "no verdict here", self.art), (2000, 2000))
        self.write("gemini/t100-notes.md", "not a review", self.art)
        os.utime(self.write("claude-reviews/T-100-2026.md", "**VERDICT: PASS**", self.art), (3000, 3000))
        self.write("review/t1000-other.md", "VERDICT: other task", self.art)
        out = self.brief()[0]
        listed = re.findall(r"^- .*$", out, re.M)
        self.assertEqual(len(listed), brief.FILED_CAP)
        self.assertIn("claude-reviews/T-100-2026.md: **VERDICT: PASS**", listed[0])
        self.assertTrue(listed[1].endswith("gemini/t100-review-2026.md"))
        self.assertTrue(listed[2].endswith("review/t100-diag-6.md: VERDICT: FAIL 6"))
        self.assertNotIn("t1000", out)
        self.assertNotIn("t100-notes", out)

    def test_pastes_the_repeats_entry_naming_the_task(self):
        self.write("notes/repeats.md", "# Repeat asks\n\nThe next brief carries the whole entry.\n\n## Other\n- Open: T-1000.\n\n"
                                       "## Gaps in drawn lines\n- Her words: gaps.\n- Open: `T-100` [P1].\n")
        out = self.brief()[0]
        self.assertIn("start by saying why the last fix didn't reach her", out)
        self.assertIn("## Gaps in drawn lines\n- Her words: gaps.\n- Open: `T-100` [P1].\n", out)
        self.assertNotIn("## Other", out)

    def test_her_words_naming_the_task_capped(self):
        words = "".join(f"- ~16:{i:02}: \"word {i}\" -> T-100\n" for i in range(7))
        self.write("notes/handoff.md", "# Handoff\n\n## Next\n1. T-100 running.\n\n## Her words (12-08)\n" + words
                   + "- ~15:00: \"about T-1000\"\n")
        out = self.brief()[0]
        self.assertIn("Her words on T-100 (trainworld/notes/handoff.md, newest first):\n- ~16:00: \"word 0\"\n", out)
        self.assertIn("word 4", out)
        self.assertNotIn("word 5", out)
        self.assertNotIn("-> T-100", out)
        self.assertNotIn("T-100 running", out)
        self.assertNotIn("T-1000", out)
        # --her-words replaces the handoff.md scrape
        out_flag = self.brief(her_words=["exact quote"])[0]
        self.assertIn("Her words on T-100: exact quote\n", out_flag)
        self.assertNotIn("word 0", out_flag)

        # multi-" -> " line stays intact (not mangled)
        self.write("notes/handoff.md", "# Handoff\n\n## Her words (12-09)\n- ~16:00: \"yes\" -> T-100 -> notes/T-100-check.md\n")
        self.assertIn("- ~16:00: \"yes\" -> T-100 -> notes/T-100-check.md", self.brief()[0])

    def test_opens_with_purpose_and_has_simpler_and_settled_fate_lines(self):
        self.write("LINES.md", "# Lines\n\n- checks | Tool checks | Desc.\n")
        self.write("CLAUDE.md", "| Kind of change | In your tree |\n|---|---|\n| Trip figures, sim | Rust tests |\n")
        self.write("TASKS.md", "# Tasks\n\n- T-100 [P1] {L:checks} {after:T-90} The task\n"
                               "  - Context: why this matters\n"
                               "  - Goal: what is true when done\n"
                               "- T-101 [P2] {L:checks} {after:T-100} Next step\n")
        out = self.brief()[0]
        lines = out.splitlines()
        self.assertTrue(lines[0].startswith("Task T-100: The task."))
        self.assertEqual(lines[1], "Context: why this matters")
        self.assertEqual(lines[2], "Goal: what is true when done")
        self.assertEqual(lines[3], "Part of: line checks (Tool checks); waited on by T-101.")
        self.assertTrue(lines[4].startswith("Kind: Tooling."))
        self.assertIn("a settled part or goal item didn't land, it is `Fate: left`", out)
        self.assertIn("'Simpler than the plan: no'", out)
        # Named-test strictness in Code written first stays unchanged
        sim_out = self.brief(kind="sim")[0]
        self.assertIn("A test your plan names keeps the expected results the plan gives it", sim_out)

    def test_edit_time_line_reads_the_plan_checks_question(self):
        line = brief.edit_time_line(ROOT, brief.KINDS["edit"])
        self.assertIn("trainworld/docs/orchestrator/plan-check.md", line[0])
        self.assertEqual(len(line), 1)
        self.assertIn("a whole-world scan inside a loop over stops, pairs or lines; a cache or cheap gate skipped", line[0])
        self.assertEqual(brief.edit_time_line(ROOT, brief.KINDS["ui"]), [])
        self.assertEqual([len(brief.edit_time_line(ROOT, brief.KINDS[k])) for k in ("sim", "logic")], [1, 1])


class LineLimitWarning(unittest.TestCase):
    def test_names_only_files_over_the_limit(self):
        w = brief.line_limit_warning(ROOT, ["fix sim/src/diagram.rs and tools/brief.py"])
        self.assertEqual(len(w), 1)
        self.assertTrue(w[0].startswith("sim/src/diagram.rs is "))
        self.assertIn("over the 2,000-line limit", w[0])

    def test_nothing_mentioned_no_warning(self):
        self.assertEqual(brief.line_limit_warning(ROOT, ["no paths here", ""]), [])


class CommittedPlan(unittest.TestCase):
    """Both brief.py and tasks.py launch refuse an untracked or modified plan/check file (T-5908)."""

    def setUp(self):
        self.root = testroot.make(self)
        self.maps = self.root.parent
        self.git("init", "-q", "-b", "master")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        (self.maps / ".gitignore").write_text("/artifacts/trainworld/\n", encoding="utf-8")
        (self.root / "TASKS.md").write_text(
            "# Tasks\n\n- T-100 [P1] {L:checks} The task\n  - Context: see notes/T-80-plan.md\n"
            "- T-200 [P1] {L:checks} Shared artifact plan\n  - Context: Plan: artifacts/trainworld/review/shared.md.\n",
            encoding="utf-8",
        )
        (self.root / "notes" / "board-live.json").write_text(json.dumps({"agents": [], "upnext": []}), encoding="utf-8")
        self.git("add", ".gitignore", "trainworld/TASKS.md")
        self.git("commit", "-q", "-m", "base")
        self.r = tasks.Root(str(self.root))

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.maps), *args], check=True, capture_output=True, creationflags=NO_WINDOW)

    def write(self, rel, body, base=None):
        p = (base or self.root) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
        return p

    def build_brief(self, tid="T-100"):
        a = argparse.Namespace(task=tid, kind="tooling", model="m", tree="t100", decisions=None,
                               invariant=False, todo=None)
        with contextlib.redirect_stderr(io.StringIO()):
            return brief.build(a, str(self.root))

    def launch(self, tid="T-100", tree="t100"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), mock.patch.object(tasks, "overlap_refusal", return_value=""):
            code = tasks.cmd_launch(self.r, SimpleNamespace(
                names=[tree], task=tid, tree=tree, model=None, diagnosis=None))
        return code, buf.getvalue()

    def test_refuses_untracked_and_modified_plan_or_check(self):
        self.write("notes/T-100-plan.md", "plan\n")
        self.write("notes/T-100-check.md", "VERDICT: simplest\n")
        # both untracked
        with self.assertRaises(SystemExit) as cm:
            self.build_brief()
        self.assertIn("commit ", str(cm.exception))
        self.assertIn("trainworld/notes/T-100-plan.md", str(cm.exception))
        code, out = self.launch()
        self.assertEqual(code, 2)
        self.assertIn("commit ", out)
        self.assertIn("trainworld/notes/T-100-plan.md", out)

        # plan committed, check still untracked
        self.git("add", "trainworld/notes/T-100-plan.md")
        self.git("commit", "-q", "-m", "plan")
        with self.assertRaises(SystemExit) as cm:
            self.build_brief()
        self.assertIn("commit trainworld/notes/T-100-check.md first", str(cm.exception))
        code, out = self.launch()
        self.assertEqual(code, 2)
        self.assertIn("commit trainworld/notes/T-100-check.md first", out)

        # both committed: brief and launch both pass
        self.git("add", "trainworld/notes/T-100-check.md")
        self.git("commit", "-q", "-m", "check")
        self.assertIn(f"Plan: {brief.master_path(self.root / 'notes/T-100-plan.md')} is approved", self.build_brief())
        code, out = self.launch()
        self.assertEqual(code, 0, out)
        tasks.release(self.r, {"t100"}, match_tree=False)

        # unstaged edit to plan: refused
        self.write("notes/T-100-plan.md", "plan v2\n")
        with self.assertRaises(SystemExit) as cm:
            self.build_brief()
        self.assertIn("commit trainworld/notes/T-100-plan.md first", str(cm.exception))
        code, out = self.launch()
        self.assertEqual(code, 2)
        self.assertIn("commit trainworld/notes/T-100-plan.md first", out)

        # staged but not committed edit to plan: still refused
        self.git("add", "trainworld/notes/T-100-plan.md")
        with self.assertRaises(SystemExit) as cm:
            self.build_brief()
        self.assertIn("commit trainworld/notes/T-100-plan.md first", str(cm.exception))
        self.assertEqual(self.launch()[0], 2)

        # committed again, but shared plan is untracked: brief refuses
        self.git("commit", "-q", "-m", "plan v2")
        self.write("notes/T-80-plan.md", "shared\n")
        with self.assertRaises(SystemExit) as cm:
            self.build_brief()
        self.assertIn("commit trainworld/notes/T-80-plan.md first", str(cm.exception))

    def invoke(self, *args, results=None, code=0):
        output = io.StringIO()
        answers = [SimpleNamespace(returncode=status, stdout=text) for status, text in
                   (results if results is not None else [(0, ""), (0, "")])]
        with mock.patch.object(brief, "command", side_effect=answers) as cmd, \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            actual = brief.main(["T-100", *args])
        self.assertEqual(actual, code, output.getvalue())
        return output.getvalue(), [call.args for call in cmd.call_args_list]

    def test_launch_and_start_from_plan(self):
        self.write("sim/src/net/a.rs", "type Alias = u8;\nfn one() {}\nfn two() {}\n")
        self.write("app/src/i18n/en.json", "{}")
        self.write("notes/T-100-plan.md", "# Plan\n\n## Production files (for --files)\n"
                   "net/a.rs#Alias#one#missing,trainworld/sim/src/net/new.rs#fresh\n"
                   "app/src/i18n/en.json\ntrainworld/docs/x.md, trainworld/changelog/next.json\n"
                   "CLAUDE.md DECISIONS.md\nsim/src/net/a.rs is also T-9's.\n\n## Estimate\nsim/src/other.rs#far\n")
        self.write("notes/T-100-check.md", "VERDICT: simplest\n")
        self.git("add", "trainworld")
        self.git("commit", "-q", "-m", "plan")
        diagnosis = 'tested "a b" against the old premise'
        messages = "T-100: marked\nboard: t100 on T-100\nup next: dropped T-100\nwarning: w\ncaution: c\nRECONSIDER x\n"
        out, (launch, start) = self.invoke("--model", "astra", "--diagnosis", diagnosis, results=[(0, messages), (0, "worker\nwarning: stale")])
        path = self.maps / "artifacts/trainworld/scratch/orchestrator/brief-t100.md"
        files = "trainworld/sim/src/net/a.rs#Alias#one,trainworld/sim/src/net/new.rs#*,trainworld/app/src/i18n/en.json"
        common = ("--task", "T-100", "--tree", "t100", "--model", "gpt-6.3-astra")
        self.assertEqual(launch, ("tasks.py", "launch", "t100", *common, "--files", files, "--diagnosis", diagnosis))
        self.assertEqual(start, ("codex_agent.py", "start", "t100", "--brief", str(path), *common, "--new-tree"))
        self.assertIn("Kind: Trip figures, sim", path.read_text(encoding="utf-8"))
        self.assertIn("warning: w\ncaution: c\nRECONSIDER x\nwarning: stale\nstarted t100: Astra on T-100, sim budget, 3 files held", out)
        self.assertIn("sim/src/net/new.rs (held), not held: sim/src/net/a.rs#missing", out)
        self.assertNotIn("board:", out)
        preview, calls = self.invoke("--no-start", results=[])
        self.assertFalse(calls)
        self.assertIn(files, preview)
        self.assertIn(str(path), preview)
        self.assertNotIn("(held)", preview)

    def test_defaults_from_resolved_files(self):
        for rel in ("sim/src/net/a.rs", "app/src/a.ts", "tools/a.py", "checks/a.mjs", "tools/test_a.py"):
            self.write(rel, "x")
        self.git("add", "trainworld")
        self.git("commit", "-q", "-m", "code")
        models = brief.worker_models
        model = models.worker_model(models.CODE_MODEL)
        script = next(tool for family, tool in (("claude", "builder.py"), ("codex", "codex_agent.py"),
                                                ("gemini", "gemini_agent.py"))
                      if models.CODE_MODEL in models.MODELS[family])
        for files, row in (
                ("net/a.rs,tools/test_a.py,checks/a.mjs,docs/x.md", "Trip figures, sim"),
                ("app/src/a.ts", "App logic"),
                ("checks/a.mjs", "Tooling")):
            _, (launch, start) = self.invoke("--files", files)
            for call in (launch, start):
                self.assertEqual(call[call.index("--model") + 1], model)
            self.assertNotIn("--trivial", launch)
            self.assertEqual(start[0], script)
            self.assertIn(f"Kind: {row}.", self.started_brief())

    def started_brief(self):
        return (self.maps / "artifacts/trainworld/scratch/orchestrator/brief-t100.md").read_text(encoding="utf-8")

    def test_tooling_game_run_refused_before_writing(self):
        proof = "Proof: one game run with play.mjs."
        self.write("notes/T-100-plan.md", proof + "\n")
        out, calls = self.invoke("--files", "none", code=2)
        self.assertFalse(calls)
        self.assertFalse((self.maps / "artifacts/trainworld/scratch/orchestrator/brief-t100.md").exists())
        for hint in (proof, "--kind logic", "Budget: logic"):
            self.assertIn(hint, out)

    def test_plan_budget_overrides_files_and_yields_to_flag(self):
        self.write("notes/T-100-plan.md", "Proof: one game run.\nBudget: logic\n")
        with mock.patch.object(brief, "uncommitted_plan_error", return_value=None):
            self.invoke("--files", "none")
            self.assertIn("Kind: App logic.", self.started_brief())
            self.invoke("--files", "none", "--kind", "edit")
            self.assertIn("Kind: Edit speed.", self.started_brief())

    def test_refused_files_never_write(self):
        for entry in ("compile.rs", "sim/src/track/", "net/missing.rs", "tools/brief.py"):
            self.write("notes/T-100-plan.md", "## Production files\n" + entry)
            out, calls = self.invoke(code=2, results=[])
            self.assertIn(entry, out)
            self.assertFalse(calls)
        for args in (["--files", "none"], ["--files", "tools/a.py"]):
            self.assertIn("remove --files", self.invoke(*args, code=2, results=[])[0])
        self.write("notes/T-100-check.md", "## Production files\nanother.py")
        self.assertIn("2 Production files blocks", self.invoke(code=2, results=[])[0])
        self.assertFalse(brief.twpaths.scratch("orchestrator").exists())

    def test_launch_refusal_and_start_failure(self):
        refusal = "Not launched: busy\nwait for other tree\nor change the plan\n"
        out, (launch,) = self.invoke("--files", "none", "--trivial", "small", results=[(2, refusal)], code=2)
        self.assertNotIn("--files", launch)
        self.assertEqual(launch[-2:], ("--trivial", "small"))
        self.assertEqual(out, "Not started: " + refusal)
        out, (launch, start, release) = self.invoke("--tree", "t100b", "--files", "none", "--model", "helium",
                                                   results=[(0, ""), (1, "start failed"), (0, "")], code=2)
        self.assertIn("start failed", out)
        self.assertEqual(release, ("tasks.py", "release", "t100b"))
        self.assertIn("gemini-helium-xhigh", start)
        self.assertEqual(launch[2], start[2])
        self.assertEqual(start[2], "t100b")

    def test_gitignored_artifact_plan_allowed(self):
        self.write("artifacts/trainworld/review/shared.md", "plan\nVERDICT: simplest\n", base=self.maps)
        code, out = self.launch(tid="T-200", tree="t200")
        self.assertEqual(code, 0, out)


if __name__ == "__main__":
    unittest.main()
