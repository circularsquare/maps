Agent floor raised to MIN_AGENTS = 2, TARGET_AGENTS = 4 in tools/tasks.py (Anita 2026-12-05).
tools/test_allow_fewer.py shifted: default board has 2 agents, knobs pinned (2, 4), wants_start and allow-fewer range cases moved to 2..3, handoff line "(2/4)".
docs/orchestrator.md "Agent floor" line updated to target 4 / floor 2.
NOT RUN: ruff, unittest and line-limit were denied by the sandbox, so the test edits are unverified.
