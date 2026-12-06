"""Unit tests for tools/git_rm_guard.py and its three enforcers (T-5503).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_git_rm_guard.py
"""
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import claude_agent  # noqa: E402
import gemini_agent  # noqa: E402
import git_rm_guard as g  # noqa: E402

OK = ["git rm trainworld/app/src/old.ts", "git rm -- trainworld/tools/x.py trainworld/docs/a.md",
      "git rm trainworld/notes/T-5503.md", "git rm trainworld/notes/old-handoff.txt"]
DENIED = [
    "git rm -r trainworld/app/src", "git rm -f trainworld/a.py", "git rm --force trainworld/a.py",
    "git rm --cached trainworld/a.py", "git rm -rf trainworld/a", "git rm trainworld/a.py -r", "git rm",
    "git rm --", "git rm ../x.py", "git rm trainworld/../x.py", "git rm trainworld/app/../../x", "git rm src/a.ts",
    "git rm /etc/passwd", "git rm C:/x/trainworld/a.py", "git rm trainworld", "git rm trainworld/",
    "git rm trainworld/*.py", "git rm trainworld/a?.py", "git rm trainworld/[ab].py", "git rm 'trainworld/a.py'",
    "git rm trainworld/a.py; rm -rf x", "git rm trainworld/a.py && git push", "git rm trainworld/a.py | cat",
    "git rm trainworld/a.py > out", "git rm trainworld/$X", "git rm trainworld\\a.py",
    "git rm trainworld/data/x.json", "git rm trainworld/app/node_modules/x/y.js", "git rm trainworld/artifacts/a",
    "git rm trainworld/.tw-trees/a/b", "git rm trainworld/.claude/settings.json", "git rm trainworld/x/.git/config",
    "git rm trainworld/TASKS.md", "git rm trainworld/TODO.md", "git rm trainworld/DECISIONS.md",
    "git rm trainworld/ARCHIVE.md", "git rm trainworld/ARCHIVE-to-2026-10-19.md", "git rm trainworld/LINES.md",
    "git rm trainworld/CLAUDE.md", "git rm trainworld/GEMINI.md", "git rm trainworld/SPEC.md",
    "git rm trainworld/notes/handoff.md", "git rm trainworld/notes/asks.json", "git rm trainworld/notes/asks-log.jsonl",
    "git rm trainworld/changelog/next.json", "git rm trainworld/a.py trainworld/TASKS.md", "git rm trainworld/tasks.md",
    "git rm trainworld/ToDo.md", "git rm trainworld/TODO.MD", "git rm trainworld/TaSkS.md",
    "git rm trainworld/docs/SPEC.md",
    "git -C ../maps rm trainworld/a.py", "git -C . rm trainworld/a.py", "git --no-pager rm trainworld/a.py",
    'git -C "a b" rm trainworld/a.py',
]


class Verdict(unittest.TestCase):
    def test_allowed(self):
        for c in OK:
            self.assertIsNone(g.verdict(c), c)

    def test_denied(self):
        for c in DENIED:
            self.assertIsNotNone(g.verdict(c), c)

    def test_other_commands_are_not_its_business(self):
        for c in ("git status", "git -C . status", "git log --grep=rm", "git -C . log --grep=rm",
                  'git grep "git rm" trainworld', "python -m unittest x", "", None):
            self.assertIsNone(g.verdict(c), c)

    def test_chained_forms_are_caught(self):
        for c in ("cd x && git rm -r trainworld", "git status; git rm -rf trainworld/a",
                  "echo hi | git rm trainworld/../a", "git status && git -C . rm trainworld/a.py"):
            self.assertIsNotNone(g.verdict(c), c)


class Enforcers(unittest.TestCase):
    def test_claude_allows_git_rm_and_hook_refuses_bad_ones(self):
        self.assertIn("Bash(git rm:*)", claude_agent.worker_allow_rules())
        hook = TOOLS / "ops" / "tree_guard.py"
        for cmd, code in (("git rm trainworld/a.py", 0), ("git rm -r trainworld", 2), ("git rm trainworld/TASKS.md", 2)):
            p = subprocess.run([sys.executable, str(hook)], input=json.dumps({"tool_input": {"command": cmd}}),
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, code, cmd + p.stderr)

    def test_agy_regexes_match_the_same_commands(self):
        def rx(rule):
            return re.compile(re.match(r"command\(regex:(.*)\)$", rule).group(1))
        allow, denies = rx(g.agy_allow_rule()), [rx(r) for r in g.agy_deny_rules()]

        def agy_ok(c):
            return bool(allow.fullmatch(c)) and not any(d.fullmatch(c) for d in denies)
        for c in OK + DENIED:
            self.assertEqual(agy_ok(c), g.verdict(c) is None, c)
        cfg = gemini_agent.settings()["permissions"]
        self.assertIn(g.agy_allow_rule(), cfg["allow"])
        self.assertTrue(set(g.agy_deny_rules()) <= set(cfg["deny"]))


if __name__ == "__main__":
    unittest.main()
