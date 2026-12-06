"""Runs the T-5500 drop-in patches (apply.py) on the real files in memory and tests the patched hooks; writes nothing.
    python -m unittest discover -s trainworld/notes/t5500_dropin
After apply.py has run, the patches read as 'done' and these tests run the applied files the same way."""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import apply  # noqa: E402

ROOT = apply.maps_root()
SID = "sid-1234"


def load(rel, patched=True):
    path = ROOT / rel
    text, _ = apply.read(path)
    if patched:
        text, _ = apply.patched(text, apply.PATCHES[rel])
    mod = types.ModuleType(Path(rel).stem)
    mod.__file__ = str(path)
    exec(compile(text, str(path), "exec"), mod.__dict__)
    return mod


class PatchesApplyTest(unittest.TestCase):
    def test_every_patch_applies_once(self):
        for rel, patches in apply.PATCHES.items():
            _, states = apply.patched(apply.read(ROOT / rel)[0], patches)
            self.assertTrue(all(s in ("apply", "done") for s in states), f"{rel}: {states}")


class FloorCooldownTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.hook = load(apply.CLAUDE_HOOK)
        self.n = 1
        tasks = types.SimpleNamespace(
            MIN_AGENTS=3, TARGET_AGENTS=5, UPNEXT_MIN=0,
            start_candidates=lambda r: ([{"name": f"a{i}"} for i in range(self.n)], ["T-1"], [], {"T-1": "one"}),
            free_cores=lambda maps: (0, 0), active_allow_fewer=lambda r=None: "", wants_start=lambda n, free, allowed: False)
        self.hook.STATE_DIR = Path(self.tmp.name)
        self.hook.handoffs = lambda: [("trainworld", None, f"Orchestrator: {SID}", "", "")]
        self.hook._floor_tasks = lambda: (tasks, None)
        self.hook._quiet_block = lambda *a: None

    def tearDown(self):
        self.tmp.cleanup()

    def age_state(self, secs):
        p = Path(self.tmp.name) / f"{SID}.floor.json"
        st = json.loads(p.read_text())
        st["at"] -= secs
        p.write_text(json.dumps(st))
        return st

    def test_same_reason_quiet_for_five_minutes_then_counts_on(self):
        block = self.hook.floor_block({"session_id": SID})
        self.assertEqual(block["decision"], "block")
        self.assertIsNone(self.hook.floor_block({"session_id": SID}))      # a wakeup a minute later: let through
        self.age_state(self.hook.FLOOR_COOLDOWN + 1)
        self.assertEqual(self.hook.floor_block({"session_id": SID})["decision"], "block")
        self.assertEqual(self.age_state(0)["count"], 2)

    def test_a_new_reason_blocks_at_once(self):
        self.hook.floor_block({"session_id": SID})
        self.n = 2                                                          # an agent ended: a different reason
        self.assertEqual(self.hook.floor_block({"session_id": SID})["decision"], "block")

    def test_three_reminders_still_let_through(self):
        for _ in range(3):
            self.assertEqual(self.hook.floor_block({"session_id": SID})["decision"], "block")
            self.age_state(self.hook.FLOOR_COOLDOWN + 1)
        self.assertIn("systemMessage", self.hook.floor_block({"session_id": SID}))


class AgyHookTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.agy = load(apply.AGY_HOOK)
        self.orch = types.SimpleNamespace(FLOOR_PROJECT="trainworld", STATE_DIR=Path(self.tmp.name),
                                          handoffs=lambda: [("trainworld", None, f"Orchestrator: {SID}", "", "")])
        self.tp = Path(self.tmp.name) / "transcript.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, entries):
        self.tp.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
        out = self.agy.pre_invocation(self.orch, {"conversationId": SID, "transcriptPath": str(self.tp)})
        return " ".join(s["systemMessage"]["systemMessage"] for s in out.get("injectSteps", []))

    @staticmethod
    def tokens(n):
        return {"type": "PLANNER_RESPONSE", "input_tokens": n, "cache_read_tokens": 0, "output_tokens": 0}

    def state(self):
        return json.loads((Path(self.tmp.name) / f"{SID}.agy-nudges.json").read_text())

    def test_allowlist_matches_as_before_and_deny_names_it(self):
        old = load(apply.AGY_HOOK, patched=False)
        cmds = ["venv\\Scripts\\python.exe trainworld/tools/gemini_agent.py run w1 --brief b",
                "python .tw-trees/t1/trainworld/tools/agent_cargo.py test", "python trainworld/tools/ops/snap8800.py abc",
                "node trainworld/checks/agent-tree.mjs finish t1", "git -C x commit -m y", "git push",
                'schtasks /Query /TN "trainworld orchestrator watchdog"', "python trainworld/tools/handoff.py status",
                "powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4",
                "python trainworld/board/watch.py --session x", "node trainworld/checks/smoke8800.mjs"]
        for c in cmds:
            self.assertEqual(bool(self.agy._ORCH_ALLOW_RE.match(c)), bool(old._ORCH_ALLOW_RE.match(c)), c)
        self.assertIn("Allowed unsandboxed: python trainworld/tools/{gemini_agent", self.agy._ALLOW_TEXT)

    def test_takeover_reading_is_not_fast_burn(self):
        self.assertEqual(self.call([self.tokens(90_000)]), "")              # the old rate read 90k in 4 min as burn
        self.assertEqual(self.state()["base_tokens"], 90_000)

    def test_fast_burn_from_growth_since_first_reading(self):
        self.call([self.tokens(81_000)])
        st = self.state()
        st["base_at"] -= 6 * 60
        (Path(self.tmp.name) / f"{SID}.agy-nudges.json").write_text(json.dumps(st))
        self.assertIn("Fast context burn: 99k", self.call([self.tokens(99_000)]))   # 18k in 6 min = 180k/hr

    def test_early_nudge_at_100k_once(self):
        self.assertIn("Context is at 120k", self.call([self.tokens(120_000)]))
        self.assertEqual(self.call([self.tokens(130_000)]), "")

    def test_big_output_named_once(self):
        cmd = '"venv\\\\Scripts\\\\python.exe trainworld/tools/handoff.py status"'
        entries = [{"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "view_file", "args": {"Path": '"a.md"'}},
                                                                {"name": "run_command", "args": {"CommandLine": cmd}}]},
                   {"type": "GENERIC", "step_index": 4, "content": "x" * 100},
                   {"type": "GENERIC", "step_index": 5, "content": "y" * 12_000}]
        note = self.call(entries)
        self.assertIn("One tool output was ~12k chars (run_command venv\\\\Scripts\\\\python.exe trainworld/tools/handoff.py", note)
        self.assertNotIn("One tool output", self.call(entries))
        entries.append({"type": "GENERIC", "step_index": 6, "content": "z" * 11_000})
        self.assertIn("~11k chars (tool unknown)", self.call(entries))

    def test_read_code_nudge_covers_hooks(self):
        self.assertTrue(self.agy._READ_CODE_RE.search("File: c:/maps/.claude/hooks/orchestrator.py"))
        self.assertTrue(self.agy._READ_CODE_RE.search("trainworld/tools/handoff.py"))


class SkillTest(unittest.TestCase):
    def test_wakeup_uses_wake_status(self):
        text, _ = apply.patched(apply.read(ROOT / apply.SKILL)[0], apply.PATCHES[apply.SKILL])
        self.assertIn("handoff.py status --wake", text)
        self.assertNotIn("200k/40k", text)


if __name__ == "__main__":
    unittest.main()
