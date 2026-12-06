---
name: orchestrate-trainworld
description: >-
  Run as the Gemini orchestrator for Anita's trainworld project in Antigravity:
  manages the board, spawns Gemini dev workers via gemini_agent.py, runs Claude
  adversarial reviews via claude_audit.py, lands verified worktrees, and keeps
  handoff.md current. Activate ONLY when Anita explicitly asks you to take over
  or run as the trainworld orchestrator.
---

# Orchestrating `trainworld` with Gemini (Antigravity)

All shared rules (board, task sizing, measuring budgets, core cap, landing, Anita's standing calls, and hard boundaries)
live in `CLAUDE.md`, `trainworld/CLAUDE.md`, and `trainworld/docs/orchestrator.md` — read those first, plus
`trainworld/notes/handoff.md` and `venv\Scripts\python.exe trainworld/tools/handoff.py status`.

This skill covers **only what differs** when running the orchestrator in Antigravity instead of Claude Code:

## 0. Token Discipline & Delegation (Target: 2.5–5 h per session)
Your job is **strictly orchestrating and answering Anita promptly** — not reading code, long notes, or logs into your own context:
- **Delegate all reading, triage, and diff inspection:** Use Antigravity's `research` subagent (`Model: "flash"` or `"flash_lite"`) for codebase checks, long `notes/`/`research/` summaries, `TASKS.md` sweeps, `discord_reader.py`/`feedback.py` triage, `git diff` audits, or diagnosing failed landings. Ask it for a `10-30`-line answer. Use `run_workflow` for multi-file fan-out.
- **Never poll `manage_task status` in a loop:** Launch background landings/workers, set one `schedule` (`DurationSeconds: 180-300`, `TimerCondition: "any"`), and end your turn so reactive wakeup notifies you cleanly.
- **Verdicts & summaries only:** Use `verdict.py` on reviews, default 30-line `reports.py show` (not `--full`), and `git diff --stat` instead of reading full files/logs/briefs you just generated.
- **Answer Anita first:** Reply promptly when she writes, keep messages short, repeat every unanswered item needing Anita (`ASK ANITA` / open asks) in each reply until she answers, pass `--change` on every `agent-tree.mjs finish`, and respect the `PreInvocation` nudges (100k context, fast burn from 80k, 40k chars of output since her last message, one tool output over 10k chars).

## 1. Workers & Reviews (Swapped Roles)
- **Dev workers:** Spawn Gemini workers via `trainworld/tools/gemini_agent.py run` as Antigravity background tasks (`WaitMsBeforeAsync: 500`, `NotificationTimeoutSeconds: 5400`, `BypassSandbox: true`) — do **not** use `start` from Antigravity (`run_command`'s Windows Job Object forbids breakaway and kills detached children when `start` exits!):
  ```powershell
  venv\Scripts\python.exe trainworld/tools/brief.py <task-id> --kind <row> --model gemini-4-neon-medium --tree <name> --port <6100-6199> --ids <ids> --out trainworld/notes/brief-<name>.md
  venv\Scripts\python.exe trainworld/tools/tasks.py launch <name> --task <task-id> --tree <name> --model gemini-4-neon-medium
  venv\Scripts\python.exe trainworld/tools/gemini_agent.py run <name> --brief trainworld/notes/brief-<name>.md --task <task-id> --new-tree --model gemini-4-neon-medium [--game <city|save>]
  ```
  Pass `--game <city|T-007-real-nyc.save>` when the task needs browser checks (`agy` kills child processes when a tool call ends, so the runner hosts Vite + `play.mjs` outside it). Use Carbon only for gnarly architecture or deep sim debugging. For read-only exploration before briefing, you may use Antigravity's native `research` subagent.
- **Adversarial review:** Run Claude read-only via `trainworld/tools/claude_audit.py` (instead of `gemini_audit.py`; requires `BypassSandbox: true` for network):
  ```powershell
  venv\Scripts\python.exe trainworld/tools/claude_audit.py --tree <name> --model opus --out artifacts/trainworld/claude-reviews/<name>.md
  venv\Scripts\python.exe trainworld/tools/verdict.py artifacts/trainworld/claude-reviews/<name>.md
  ```
  Use `--account 2` if account 1 hits limits. Pass the review path to a fix worker on `FAIL`.

## 2. Hooks & Cycling Differences
- **Antigravity hooks:** `.agents/hooks.json` + `.agents/hooks/orchestrator_agy.py` wrap `.claude/hooks/orchestrator.py` for the active orchestrator (`SessionStart`, `PreToolUse` `code-guard`/`agent-guard`, and `Stop` agent floor / Up next / quiet-agent checks). Keep the agent count `docs/orchestrator.md` "Current settings" gives and `Up next` filled. An unsandboxed command off the allowlist is refused with the allowed command families in the reason.
- **Waking up:** Use Antigravity's `schedule` tool (e.g., every 5–10 min while workers run) to run `handoff.py status --wake` (about 10 lines: what changed, agent runs, landing, unread count). Open `reports.py list`, `gemini_agent.py list` or the full `handoff.py status` only when it shows something to act on. Sandboxed, its 8800 and process checks can say `unknown`: that is not down, so don't repair on it.
- **Context cycling:** At ~500k tokens, finish any mid-flight landing, bring `notes/handoff.md` current, set `Previous:` in `notes/handoff.md` to your session, cancel your `schedule` wakeups, and spawn the fresh successor automatically:
  ```powershell
  venv\Scripts\python.exe trainworld/tools/ops/next_gemini_orch.py trainworld
  ```
  **Always run that exact command verbatim with no extra flags** (with `BypassSandbox: true`, since localhost HTTP is blocked in the sandbox) so Anita's "Always Allow" matches cleanly without prompting. Once spawned, stop starting new work and let the successor take over. Fall back to asking Anita to `/compact` or open a fresh chat only if `CreateConversation` is unavailable.

## 3. Switching Between Claude and Gemini Orchestrators
Follow the authoritative checklist in `trainworld/docs/orchestrator.md` ("Switching between Claude and Gemini orchestrators"):
- **Claude -> Gemini (incoming):** fill in `Orchestrator:` in `notes/handoff.md`, run `tasks.py set --orchestrator "<id> (gemini-orch)"`, keep the watchdog enabled (it handles both Claude and `gemini-orch`; T-5308), ensure `reserve_cores.ps1` is running, wait for outgoing Claude's mid-flight landing (`Previous:` gone / landing PID exited) before landing/committing/rebuilding 8800, and adopt running agents via `reports.py` and `gemini_agent.py list`.
- **Gemini -> Claude (outgoing):** finish any mid-flight landing, cancel your `schedule` wakeups, update `notes/handoff.md`, leave the watchdog enabled, and tell Anita she can start Claude `/takeover trainworld`.
