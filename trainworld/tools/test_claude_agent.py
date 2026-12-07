"""Unit tests for claude_agent.py worker permission lockdown (T-5362).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_claude_agent.py
"""
import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import claude_agent  # noqa: E402
import gemini_agent  # noqa: E402


class ClaudeAgentLockdownTests(unittest.TestCase):
    def test_build_claude_cmd_isolates_settings_and_mcp(self):
        settings_path = Path("C:/tmp/worker-settings.json")
        mcp_path = Path("C:/tmp/mcp-empty.json")
        cmd = claude_agent.build_claude_cmd(
            "claude",
            "opus",
            effort="medium",
            settings_path=settings_path,
            mcp_config_path=mcp_path,
        )
        self.assertNotIn("--dangerously-skip-permissions", cmd)
        idx_sources = cmd.index("--setting-sources")
        self.assertEqual(cmd[idx_sources + 1], "")
        idx_settings = cmd.index("--settings")
        self.assertEqual(cmd[idx_settings + 1], str(settings_path))
        idx_mcp = cmd.index("--mcp-config")
        self.assertEqual(cmd[idx_mcp + 1], str(mcp_path))
        self.assertIn("--strict-mcp-config", cmd)
        idx_mode = cmd.index("--permission-mode")
        self.assertEqual(cmd[idx_mode + 1], "acceptEdits")
        for tool in ("Agent", "WebFetch", "WebSearch", "NotebookEdit", "PowerShell"):
            self.assertIn(tool, claude_agent.DISALLOWED_TOOLS)
            self.assertIn(tool, cmd)
        idx_effort = cmd.index("--effort")
        self.assertEqual(cmd[idx_effort + 1], "medium")

    def test_worker_settings_blocks_dangerous_ops_and_protected_docs(self):
        cfg = claude_agent.worker_settings()
        self.assertTrue(cfg["disableClaudeAiConnectors"])
        self.assertFalse(cfg["enableAllProjectMcpServers"])

        allow = cfg["permissions"]["allow"]
        deny = cfg["permissions"]["deny"]

        # Safe worker commands allowed; bare Edit/Write and unconstrained agent_cargo.py:* NOT allowed.
        self.assertIn("Read", allow)
        self.assertIn("Grep", allow)
        self.assertIn("Glob", allow)
        self.assertNotIn("Edit", allow)
        self.assertNotIn("Write", allow)
        self.assertIn("Bash(git status:*)", allow)
        self.assertIn("Bash(npm run check --prefix trainworld/app)", allow)
        self.assertIn("Bash(node trainworld/checks/play.mjs:*)", allow)
        self.assertIn("Bash(python trainworld/tools/agent_cargo.py test:*)", allow)
        self.assertIn("Bash(python trainworld/tools/agent_cargo.py wasm:*)", allow)
        self.assertIn("Bash(python trainworld/tools/changelog.py add:*)", allow)
        self.assertFalse(any(r.endswith("agent_cargo.py:*)") for r in allow))
        # Filtered runs (`test t5418_`, `test --lib x -- --nocapture`) ride the `test:*` prefix for every interpreter prefix;
        # agent_cargo.parse_test_opts is what rejects unsafe filter args. Raw `cargo`/`--tree` forms stay unallowed.
        for py in ("python", "python3", "venv/Scripts/python.exe"):
            self.assertIn(f"Bash({py} trainworld/tools/agent_cargo.py test:*)", allow)
        self.assertFalse(any("agent_cargo.py cargo" in r or "agent_cargo.py figures" in r or "agent_cargo.py --tree" in r
                             for r in allow))
        self.assertFalse(any("commit" in r or "push" in r or "restart_serve" in r or "r2_purge" in r for r in allow))

        # Backstop denies mirror agy_session.backstop_rules + gemini_agent.PROTECTED.
        for rule in (
            "Bash(git commit:*)",
            "Bash(git * commit:*)",
            "Bash(git push:*)",
            "Bash(git * push:*)",
            "Bash(git reset:*)",
            "Bash(git stash:*)",
            "Bash(git -C:*)",
            "Bash(git -c:*)",
            "Bash(git * --output*)",
            "Bash(aws:*)",
            "Bash(*boto3*)",
            "Bash(cargo:*)",
            "Bash(taskkill:*)",
            "Bash(*8800*)",
            "Bash(*agent-tree*)",
            "Bash(*smoke.mjs*)",
            "Bash(*tools/ops/*)",
            "Bash(*tools/aws/*)",
            "Bash(*/cores.py*)",
            "Bash(* cores.py*)",
            "Bash(*/tasks.py*)",
            "Bash(*\\tasks.py*)",
            "Bash(*/handoff.py*)",
            "Bash(python -c:*)",
            "mcp__*",
        ):
            self.assertIn(rule, deny)

        for p in gemini_agent.PROTECTED:
            self.assertIn(f"Edit({p})", deny)
            self.assertIn(f"Write({p})", deny)
        for d in (".git", ".agents", ".claude"):
            self.assertIn(f"Edit({d}/**)", deny)
            self.assertIn(f"Write({d}/**)", deny)

    def test_worker_allows_local_verification_runners_and_keeps_denies(self):
        cfg = claude_agent.worker_settings()["permissions"]
        allow, deny = cfg["allow"], cfg["deny"]
        for rule in (
            "Bash(node --test trainworld/checks/*.test.mjs)",
            "Bash(node --test trainworld/checks/*)",
            "Bash(node trainworld/checks/branch-delta.mjs)",
            "Bash(node trainworld/checks/branch-delta.mjs:*)",
            "Bash(node trainworld/checks/deletes.mjs)",
            "Bash(node trainworld/checks/deletes.mjs:*)",
            "Bash(node trainworld/checks/look.mjs:*)",
            "Bash(npm --prefix trainworld/app run check)",
            "Bash(npx --prefix trainworld/app tsc --noEmit)",
            "Bash(npx tsc --noEmit)",
            "Bash(ruff check:*)",
        ):
            self.assertIn(rule, allow)
        for py in ("python", "venv/Scripts/python.exe", "venv\\Scripts\\python.exe"):
            for rule in (
                f"Bash({py} -m unittest:*)",
                f"Bash({py} -m ruff check:*)",
                f"Bash({py} -m py_compile:*)",
                f"Bash({py} trainworld/tools/*.py:*)",
                f"Bash({py} trainworld/pipeline/test_*.py:*)",
                f"Bash({py} trainworld/board/linecounts.py --dry-run)",
                *[f"Bash({py} trainworld/tools/agent_cargo.py {s})" for s in ("test", "check", "wasm", "tested")],
            ):
                self.assertIn(rule, allow)
        for r in allow:
            self.assertNotIn(" -c", r)
            for bad in ("smoke.mjs", "agent-tree", "deploy.py", "8800", "tools/ops/", "cores.py", "tasks.py", "handoff.py"):
                self.assertNotIn(bad, r)
        for rule in ("Bash(python:*)", "Bash(npm:*)", "Bash(node:*)"):
            self.assertNotIn(rule, allow)
        for rule in (
            "Bash(git commit:*)", "Bash(git push:*)", "Bash(git reset:*)", "Bash(git stash:*)", "Bash(git checkout:*)",
            "Bash(cargo:*)", "Bash(taskkill:*)", "Bash(*8800*)", "Bash(*agent-tree*)", "Bash(*smoke.mjs*)",
            "Bash(*tools/ops/*)", "Bash(*/deploy.py*)", "Bash(python -c:*)", "Bash(python3 -c:*)", "Bash(py -c:*)",
            "Bash(rm -rf:*)", "Bash(*boto3*)", "mcp__*",
        ):
            self.assertIn(rule, deny)

    def test_worker_hooks_include_guards_only(self):
        hooks = claude_agent.worker_settings()["hooks"]
        self.assertEqual(list(hooks.keys()), ["PreToolUse"])
        cmds = [h["command"] for entry in hooks["PreToolUse"] for h in entry["hooks"]]
        self.assertTrue(any("trainworld/tools/aws/guard.py --hook" in c for c in cmds))
        self.assertTrue(any("trainworld/tools/ops/tree_guard.py" in c for c in cmds))
        self.assertFalse(any("orchestrator.py" in c or "reports.py" in c for c in cmds))

    def test_dry_run_outputs_isolated_cmd_and_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            brief = Path(tmp) / "brief.md"
            brief.write_text("Test brief\n", encoding="utf-8")
            args = argparse.Namespace(
                name="demo",
                brief=str(brief),
                task="T-5362",
                tree="demo",
                new_tree=False,
                model="opus",
                account=2,
                effort="",
                game=None,
                timeout=30,
                dry_run=True,
                run_dir=None,
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = claude_agent._dry_run(args, Path(tmp) / "demo")
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("--setting-sources", out)
            self.assertIn("--settings", out)
            self.assertIn("--strict-mcp-config", out)
            self.assertIn("WORKER_SETTINGS:", out)
            settings_block = out.split("WORKER_SETTINGS:\n", 1)[1].split("\nPROMPT:\n", 1)[0]
            parsed = json.loads(settings_block)
            self.assertTrue(parsed["disableClaudeAiConnectors"])
            self.assertIn("Bash(git push:*)", parsed["permissions"]["deny"])


if __name__ == "__main__":
    unittest.main()
