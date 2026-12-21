---
name: orchestrate-trainworld
description: >-
  Run as the Gemini orchestrator for Anita's trainworld project in Antigravity:
  manages the board, spawns Gemini dev workers via gemini_agent.py, runs code
  reviews via close_check.py, lands verified worktrees, and keeps
  handoff.md current. Activate ONLY when Anita explicitly asks you to take over
  or run as the trainworld orchestrator.
---

# Orchestrating `trainworld` with Gemini (Antigravity)

All shared rules (board, task sizing, measuring budgets, core cap, landing, Anita's standing calls, and hard boundaries)
live in `CLAUDE.md`, `trainworld/CLAUDE.md`, and `trainworld/docs/orchestrator.md` — read those first, plus
`trainworld/notes/handoff.md` and `venv\Scripts\python.exe trainworld/tools/handoff.py status`.

This skill covers **only what differs** when running the orchestrator in Antigravity instead of Claude Code:

## 0. Token Discipline & Delegation
- **Delegate all reading, triage, and diff inspection:** Use Antigravity's `research` subagent (`Model: "flash"` or `"flash_lite"`) for codebase checks, long `notes/`/`research/` summaries, `TASKS.md` sweeps, `discord_reader.py`/`feedback.py` triage, `git diff` audits, or diagnosing failed landings. Ask it for a `10-30`-line answer. Use `run_workflow` for multi-file fan-out.
- **Never poll `manage_task status` in a loop:** Launch background landings/workers, set one `schedule` (`DurationSeconds: 180-300`, `TimerCondition: "any"`), and end your turn so reactive wakeup notifies you cleanly.

## 1. Workers & Reviews (Swapped Roles)
- **Dev workers:** Spawn Gemini workers via `trainworld/tools/gemini_agent.py run` as Antigravity background tasks (`WaitMsBeforeAsync: 500`, `NotificationTimeoutSeconds: 5400`, `BypassSandbox: true`) — do **not** use `start` from Antigravity (`run_command`'s Windows Job Object forbids breakaway and kills detached children when `start` exits!):
  ```powershell
  venv\Scripts\python.exe trainworld/tools/brief.py <task-id> --kind <row> --model neon --tree <name> --no-start
  venv\Scripts\python.exe trainworld/tools/tasks.py launch <name> --task <task-id> --tree <name> --model gemini-4-neon-medium --files <printed-files>
  venv\Scripts\python.exe trainworld/tools/gemini_agent.py run <name> --brief <printed-brief-path> --task <task-id> --tree <name> --new-tree --model neon
  ```
  Omit `--files` when the list is empty and `--new-tree` for an existing tree. Add `--game <city|save>` for browser checks.
  Pass `--game <city|T-007-real-nyc.save>` when the task needs browser checks (`agy` kills child processes when a tool call ends, so the runner hosts Vite + `play.mjs` outside it). Use Carbon only for gnarly architecture or deep sim debugging. For read-only exploration before briefing, you may use Antigravity's native `research` subagent.
- **Code reviews** follow `trainworld/docs/orchestrator/landing.md`. Have an authorized orchestrator run the background command below. Antigravity's unsandboxed allowlist does not include it. For a standalone Claude read of an already saved patch use `claude_audit.py --diff <patch> --brief <brief> --out <answer>`.
  ```powershell
  venv\Scripts\python.exe trainworld/tools/close_check.py <task-id> --review --tree <name>
  ```
  Settle any PLAN CHANGE before resuming. Keep image and text reviews separate and land with `agent-tree.mjs finish`.

## 2. Hooks & Cycling Differences
- **Antigravity hooks:** `.agents/hooks.json` + `.agents/hooks/orchestrator_agy.py` wrap `.claude/hooks/orchestrator.py` for the active orchestrator (`SessionStart`, `PreToolUse` `code-guard`/`agent-guard`, and `Stop` agent floor / Up next / quiet-agent checks). Keep the agent count `docs/orchestrator.md` "Current settings" gives and `Up next` filled. An unsandboxed command off the allowlist is refused with the allowed command families in the reason.
- **Waking up:** Use Antigravity's `schedule` tool (e.g., every 5–10 min while workers run) to run `handoff.py status --wake` (about 10 lines: what changed, agent runs, landing, unread count). Open `reports.py list`, `gemini_agent.py list` or the full `handoff.py status` only when it shows something to act on. Sandboxed, its 8800 and process checks can say `unknown`: that is not down, so don't repair on it.
- **Context cycling:** At ~500k tokens, finish any mid-flight landing, bring `notes/handoff.md` current, set `Previous:` in `notes/handoff.md` to your session, cancel your `schedule` wakeups, and spawn the fresh successor automatically:
  ```powershell
  venv\Scripts\python.exe trainworld/tools/ops/next_gemini_orch.py trainworld
  ```
  **Always run that exact command verbatim with no extra flags** (with `BypassSandbox: true`, since localhost HTTP is blocked in the sandbox) so Anita's "Always Allow" matches cleanly without prompting. Once spawned, stop starting new work and let the successor take over. Fall back to asking Anita to `/compact` or open a fresh chat only if `CreateConversation` is unavailable.

## 3. Switching Between Claude and Gemini Orchestrators
Follow the authoritative checklist in `trainworld/docs/orchestrator/handover.md`.
