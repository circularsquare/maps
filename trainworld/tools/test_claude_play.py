"""Unit tests for claude_play.py worker permission lockdown (T-5387).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_claude_play.py
"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import claude_agent  # noqa: E402
import claude_play  # noqa: E402
import gemini_agent  # noqa: E402


class ClaudePlayLockdownTests(unittest.TestCase):
    def test_build_claude_cmd_isolates_settings_and_mcp(self):
        mcp_path = Path("C:/tmp/mcp-config.json")
        settings_path = Path("C:/tmp/worker-settings.json")
        cmd = claude_play.build_claude_cmd(
            "claude",
            mcp_path,
            model="opus",
            settings_path=settings_path,
            effort="medium",
            resume="sess-123",
        )
        self.assertNotIn("--dangerously-skip-permissions", cmd)
        self.assertNotIn("--permission-mode", cmd)
        idx_sources = cmd.index("--setting-sources")
        self.assertEqual(cmd[idx_sources + 1], "")
        idx_settings = cmd.index("--settings")
        self.assertEqual(cmd[idx_settings + 1], str(settings_path))
        idx_mcp = cmd.index("--mcp-config")
        self.assertEqual(cmd[idx_mcp + 1], str(mcp_path))
        self.assertIn("--strict-mcp-config", cmd)
        idx_effort = cmd.index("--effort")
        self.assertEqual(cmd[idx_effort + 1], "medium")
        idx_resume = cmd.index("--resume")
        self.assertEqual(cmd[idx_resume + 1], "sess-123")

        for tool in (
            "Bash",
            "PowerShell",
            "Edit",
            "Write",
            "MultiEdit",
            "NotebookEdit",
            "WebFetch",
            "WebSearch",
            "Agent",
        ):
            self.assertIn(tool, claude_play.DISALLOWED_TOOLS)
            self.assertIn(tool, cmd)

    def test_worker_settings_blocks_all_mutations_and_allows_only_play_mcp(self):
        cfg = claude_play.worker_settings()
        self.assertTrue(cfg["disableClaudeAiConnectors"])
        self.assertFalse(cfg["enableAllProjectMcpServers"])

        allow = cfg["permissions"]["allow"]
        deny = cfg["permissions"]["deny"]

        # Playtesters can only read repo files and call trainsworld-play MCP tools.
        self.assertEqual(allow, ["Read", "Grep", "Glob", f"mcp__{claude_play.MCP_SERVER_NAME}__*"])
        self.assertFalse(any(r.startswith(("Bash", "PowerShell", "Edit", "Write")) for r in allow))

        # Blanket denies block all shell/file-mutation/network/subagent tools.
        for rule in (
            "Bash",
            "Bash(*)",
            "PowerShell",
            "PowerShell(*)",
            "Edit",
            "Edit(*)",
            "Write",
            "Write(*)",
            "MultiEdit",
            "MultiEdit(*)",
            "NotebookEdit",
            "NotebookEdit(*)",
            "WebFetch",
            "WebSearch",
            "Agent",
        ):
            self.assertIn(rule, deny)

        # Inherits claude_agent backstops for dangerous commands and protected docs.
        for rule in (
            "Bash(git commit:*)",
            "Bash(git * commit:*)",
            "Bash(git push:*)",
            "Bash(git * push:*)",
            "Bash(git reset:*)",
            "Bash(git stash:*)",
            "Bash(git -c:*)",
            "Bash(git * --output*)",
            "Bash(aws:*)",
            "Bash(*boto3*)",
            "Bash(cargo:*)",
            "Bash(taskkill:*)",
            "Bash(*8800*)",
            "Bash(node --test*agent-tree.mjs*)",
            "Bash(*smoke.mjs*)",
            "Bash(*python*tools/ops/*)",
            "Bash(*python*tools/aws/*)",
            "Bash(*python*/cores.py*)",
            "Bash(*python*/tasks.py*)",
            "Bash(*python*/handoff.py*)",
            "Bash(python -c:*)",
        ):
            self.assertIn(rule, deny)

        for p in gemini_agent.PROTECTED:
            self.assertIn(f"Edit({p})", deny)
            self.assertIn(f"Write({p})", deny)
        for d in (".git", ".agents", ".claude"):
            self.assertIn(f"Edit({d}/**)", deny)
            self.assertIn(f"Write({d}/**)", deny)

        # Bare mcp__* must NOT be in deny (deny overrides allow and would block trainsworld-play MCP).
        self.assertNotIn("mcp__*", deny)
        self.assertEqual(len(deny), len(set(deny)))
        for r in claude_agent.worker_deny_rules():
            if r != "mcp__*":
                self.assertIn(r, deny)

    def test_worker_hooks_include_guards_only(self):
        hooks = claude_play.worker_settings()["hooks"]
        self.assertEqual(list(hooks.keys()), ["PreToolUse"])
        cmds = [h["command"] for entry in hooks["PreToolUse"] for h in entry["hooks"]]
        self.assertTrue(any("trainworld/tools/aws/guard.py --hook" in c for c in cmds))
        self.assertTrue(any("trainworld/tools/ops/tree_guard.py" in c for c in cmds))
        self.assertFalse(any("orchestrator.py" in c or "reports.py" in c for c in cmds))

    def test_build_mcp_config_only_exposes_trainsworld_play(self):
        cfg = claude_play.build_mcp_config("node", url="http://localhost:6115/", cores=2)
        self.assertEqual(list(cfg["mcpServers"].keys()), [claude_play.MCP_SERVER_NAME])
        srv = cfg["mcpServers"][claude_play.MCP_SERVER_NAME]
        self.assertEqual(srv["command"], "node")
        self.assertEqual(srv["args"][0], str(claude_play.MCP_SERVER))
        self.assertIn("--url", srv["args"])
        self.assertIn("http://localhost:6115/", srv["args"])
        self.assertIn("--cores", srv["args"])
        self.assertIn("2", srv["args"])

    def test_dry_run_outputs_isolated_cmd_mcp_and_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "logs"
            argv = [
                "claude_play.py",
                "--account", "2",
                "--port", "6115",
                "--dry-run",
                "Smoke playtest",
            ]
            buf = io.StringIO()
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(claude_play, "LOGS", logs_dir),
                redirect_stdout(buf),
            ):
                rc = claude_play.main()
            self.assertEqual(rc, 0)
            self.assertFalse(logs_dir.exists())
            out = buf.getvalue()
            self.assertIn("--setting-sources", out)
            self.assertIn("--settings", out)
            self.assertIn("--strict-mcp-config", out)
            self.assertIn("MCP_CONFIG:", out)
            self.assertIn("WORKER_SETTINGS:", out)

            mcp_block = out.split("MCP_CONFIG:\n", 1)[1].split("\nWORKER_SETTINGS:\n", 1)[0]
            settings_block = out.split("WORKER_SETTINGS:\n", 1)[1].split("\nPROMPT:\n", 1)[0]

            parsed_mcp = json.loads(mcp_block)
            self.assertEqual(list(parsed_mcp["mcpServers"].keys()), [claude_play.MCP_SERVER_NAME])

            parsed_settings = json.loads(settings_block)
            self.assertTrue(parsed_settings["disableClaudeAiConnectors"])
            self.assertFalse(parsed_settings["enableAllProjectMcpServers"])
            self.assertIn(f"mcp__{claude_play.MCP_SERVER_NAME}__*", parsed_settings["permissions"]["allow"])
            self.assertNotIn("mcp__*", parsed_settings["permissions"]["deny"])
            self.assertIn("Bash", parsed_settings["permissions"]["deny"])
            self.assertIn("Bash(git push:*)", parsed_settings["permissions"]["deny"])


if __name__ == "__main__":
    unittest.main()
