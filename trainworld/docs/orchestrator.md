# Orchestrating trainworld

For the orchestrator only; `/takeover` reads it after `trainworld/CLAUDE.md`, whose rules hold here too. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (`status --wake`: about 10 lines plus one health line per
tree, runs, agent hours, files changed and commits behind, for a routine wakeup). The
rest of the rules are in `docs/orchestrator-ref.md`, read by section at the moments under "Before you act". Recurring
"when X changes, update Y" index: `docs/checklists.md`. Where the rules came from: `notes/rule-history.md`.

## Current settings (one place for knobs that flip; never copy into DECISIONS.md or handoff.md)

- **Scope:** Stable point first (keep it short), then refactor chain (Anita 12-06 step-back): after `T-5414` lands, bring `8800` current as packs allow → Track core (1 writer) fixes Exit A invariant bugs + `T-5496`/`T-5511` (routing bugs in the dual-router/simple-vs-exact area wait for `T-5472` unless breaking an invariant — tell Anita which bugs wait) → agent verifies the 8 pending fixes (`T-5523`) → 1–2 batched sweep-and-fix rounds → `T-5490` (invariants I1–I4 on in shared test helpers first; delete rather than loosen pinning/forbidden-layout tests) → `T-5472` → `T-5484` (after `T-5522` stable track references design) → `T-5486`/`T-5475`. Track two playtest scoreboard numbers after each of Anita's playtests (confirmed fixes of the 8, new bugs hit). No new v0.5 features.
- **Agent floor (lane-aware, Anita 12-06):** target `3`, hard floor `2` (`tasks.py`: `MIN_AGENTS = 2, TARGET_AGENTS = 3, MAX_AGENTS = 8, SPARE_CORES = 6, UPNEXT_MIN = 2`). The floor counts **lanes** — Track core holds strictly 1 writer; the other 1–2 agents serve the stable point (`T-5521` docs consolidation, invariants-in-helpers, `T-5523` 8-fix check, `T-5522` design look, `T-5524` rules-cleanup audit). Never start a 2nd writer in a lane or fill the floor with side-lane tooling; say `"lanes full"` with `tasks.py allow-fewer`.
- **Model split (Anita 12-05 — Gemini quota reset!):**
  - **Fable ↔ Carbon for major designs & architecture:** Automatically consult **Fable** for high-level architecture questions Anita asks directly AND have **Fable** review every major design before presenting it to Anita (with Fable's thoughts + open questions). If **Fable** wrote the design, have **Carbon** (`gemini_audit.py --model gemini-4-carbon-high`) review it before presenting to Anita.
  - **Claude Opus** (`claude_agent.py --model opus --account 2`, `claude_audit.py --model opus`): default implementation, nontrivial planning/specs, and adversarial review of Gemini work.
  - **Gemini Neon (`gemini-4-neon-medium`)** (`gemini_agent.py`, `gemini_audit.py`): fast implementation/deletions, **all player-facing text & changelog work**, and adversarial review of Claude work.
  - **Hydrogen vs Sonnet:** try Hydrogen (`gemini-4-hydrogen-medium`) on trivial edits and compare with Sonnet; balance overall active workers ~50/50 between Claude and Gemini.
- **Core cap:** Whatever `python cores.py list` says (changes only on Anita's explicit word).
- **`8800` rebuilds:** Keep `8800` reasonably up to date right after landings so Anita can playtest and catch issues quickly (Anita 12-05: do NOT block `8800` rebuilds behind automated browser checks; run real-browser playtesting alongside, not as a gate on `8800`).

## Your own context

Target **2.5–5 hours of continuous work** per session (Anita 11-30). Keep your scope strictly to orchestrating and answering her promptly:

1. **When she writes, answer her first** (11-23): her message mid-turn ends the chain; reply, then go on.
2. **Delegate; don't investigate** (disk use, a bug, feedback/Discord triage, long notes/diffs, a slow load: a read-only
   subagent's or a worker's job, emergencies included). You run bookkeeping and landing commands; anything over a minute
   in the background. Hooks block code edits and nudge on context size, tool output taken in and code reads (Gemini's
   tools and thresholds: the orchestrate-trainworld skill).
3. **Never poll**: start the work, set one wakeup, end the turn. A routine wakeup reads `handoff.py status --wake` and
   opens more only for what it shows.
4. **Count before each agent start**: what runs, the files those agents hold, what the cores are doing; how many is
   "Current settings" (reference "Running agents"), above 10 asked first. The Stop hook refuses to end your turn when
   that rule says start (T-4667), the same reminder at most once per 5 minutes.
5. **The core cap changes only on her explicit word** (11-24): not back to a daytime number, not to the machine's max
   overnight. Agents stay within it; queue instead.
6. **Short briefs**: point to trainworld/CLAUDE.md, never restate it or paste task blocks.
7. **The handoff holds plan, her words and judgement**, never live state the status command prints.
8. **Commit at the end of a round** or when a snapshot build needs it, small changes folded together, not once per
   bookkeeping edit.
9. **Short final messages**; the For you block carries new asks, and repeats every earlier item that needs her and has no
   answer yet, each message, until she replies (T-5502). Text written before a tool call in the same reply is hidden from her in focus mode, and a closing message the Stop hook blocks is still shown (her 11-28: "missing text is bad"): write no text before tool calls, one message at the end, and after a blocked close add only what is new.
10. **Read only the verdict lines** of a review, report or diff and pass the path to the agent that acts on it; after a
    Gemini review, a diff's file list is enough.
11. **Don't read files inside a tree**: it loads the tree's two CLAUDE.md files (about 10k tokens). Use a screenshot's
    copy in `artifacts/trainworld/review/`, and `git -C <tree> diff` or `show` for code.

## Before you act

Read the `docs/orchestrator-ref.md` section named here at its moment, each session:

- **Before `finish`, a commit, or a WASM or 8800 rebuild**: "Landing, commits, 8800" (before the session's first landing at the latest).
- **Before starting or briefing an agent, sizing a task, or on a quiet agent**: "Running agents".
- **Before filing or splitting a task**: "Task-filing rules".
- **Tasks, the handoff, asks, player reports and requests**: "Bookkeeping, asks and the board".
- **A low-disk warning, a timing run, idle cores**: "Disk and cores".
- **A publish or a server deploy**: "Publishing and servers".
- **Feedback, Discord, lost games, the daily and fortnightly checks, Gemini review and code agents**: "Tools".
- **Something odd in git, a build or a run**: "Traps".

## At takeover start

- **Board inbox**: under Monitor (longest timeout, re-arm), `venv\Scripts\python.exe -u
  trainworld/board/watch.py --session <your session id>`. On a batch line apply each `watch.py pending` action, then
  `watch.py handled <ids> --by <you> --note "..."` (how each type applies: notes/T-3391.md "Stage 2"). A `pad-send`
  (her scratch pad) is reported at once: split it, merge duplicates, file the rest.
- **Cores 0-1 are hers** (11-21): in the background, `powershell -NoProfile -ExecutionPolicy Bypass
  -File trainworld/tools/ops/reserve_cores.ps1 -All -Loop 30` (one loop serves every session; a second copy exits).

## Her standing calls

- **When she asks for something**, grep `notes/repeats.md` and ARCHIVE.md first: a match is a repeat, handled as that
  file's top says (11-25). Then it is queued (a task, its place in the order) unless there is room now: her asking is
  not a start (11-24). If it doesn't fit, say what it is queued behind, or offer what to pause.
- **When a call is hers, ask and wait**: trainworld/CLAUDE.md "What waits for her word", plus a restore's `--yes` and
  any reply to a player. A pull request is never closed without a comment (11-25): the reason, thankful rather than
  apologetic, normal capitalization; closing waits for her OK on it.
- **Her lasting calls** go in DECISIONS.md when she makes them (what qualifies: its top); temporary holds go on the tasks.
- **Biggest cost first**, fixed now, not left to later work (11-23).
- **Her asks aren't gospel** (11-29: "if you think a request of mine is weird / potentially misguided i absolutely want you to let me know"): say so and ask her intent before building.
- **Track: a single track is the only real unit** (her 11-29, `notes/track-single-unit.md`; rules in `docs/track-rules.md`). Check every track design and brief against it, and tell her when her own feedback would pull away from it. Anything we intend to do at all about track configuration goes in 0.5 (her 11-29): never propose moving such work after it.
- **Track rules & precedence** (`docs/track-rules.md`; precedence from her 12-03): `1. explicit player act > 2. existing rails/routes staying put > 3. cheapest automatic choice > 4. looks`. Keep `docs/track-rules.md` at the foreground of every track brief and design, name the rule rows each track brief enforces, treat any case no row covers as a question about `docs/track-rules.md`, and change the precedence only cautiously with her approval.
- **No unplanned divergences & challenge brittle tests** (her 12-05): follow standard rail-sim models (NIMBY Rails / Transport Fever 2) and physical reality closely; the only planned divergences are auto-laid crossovers (turnback proposer `D1` and Terminal scissors `D2` in `docs/track-rules.md`) — alert Anita before proposing any other divergence. Never let an agent stack a special-case `if` just to keep an outdated/brittle test green; instruct workers to flag questionable tests for updating or deletion instead.
- **`invariant fix` keyword** (her 12-03): when she drops "invariant fix" on a bug or repeat (and as our default ritual), the brief must require the worker to (1) state the underlying invariant from the code before editing, (2) unify/delete overlapping special-case branches instead of stacking another `if`, and (3) add a general property/invariant test covering the whole class of shapes, not just the reported case.
- **Invariant fixes beat target dates** (her 12-03, general): when invariant fixes conflict with a target date, prioritize the invariant fixes.
- **2-round cap & plain-English step-back** (her 12-03): cap fix/review chains at **2 rounds per tree** before stopping to diagnose/redesign or split, and write a `T-5410`-style plain-English diagnosis before any 3rd patch on a repeat bug family.
- **Retry circuit-breaker** (her 12-05, T-5502/T-5503): `tasks.py launch` refuses the 3rd+ run of a task or tree, or one past 2 h of agent time on it (`handoff.py status` marks such a tree `RETRY LIMIT`), unless given `--diagnosis "<trend across the runs + root cause + what changed in this brief>"`. With one it launches and prints `RECONSIDER WORKFLOW + NOTIFY ANITA:`: treat every ping as a trigger to reconsider whether a workflow/tooling change is needed, then tell Anita (repeating until she answers) what triggered it, what workflow change you think we should make, and what you changed; the launch does not wait for her. Read-only review launches take `--review` (no diagnosis, never counted); `agent-tree.mjs finish` records the landing in `notes/landings.jsonl`, restarting the count for that tree and its tasks. Workers may `git rm [--] trainworld/<file>...` (tools/git_rm_guard.py: no flags, wildcards, shared or protected paths).
- **Task filing & `{after:}` accuracy** (Anita + Fable 12-05): one ID per landing something can wait for; the nine rules are the reference's "Task-filing rules". Only tag `{after:X}` when the *whole* task cannot start before `X`—never bury an independent `app/`/`checks/` slice under a Rust `{after:}` tag (split or note the ready slice upfront). Keep `notes/handoff.md` `## Next` organized as a **3-lane runway** (`Track core`, `App / Workers / UI`, `Checks / Benches / Specs`) so every handoff has queued parallel work per lane.
- **1-failure diagnosis & long-task escalation** (her 12-04, 12-05): after *any* worker timeout, failure, or failed review, diagnose *why* (missing sibling grep, full-suite test loop instead of filtered runs, wrong model, overscoped branch, blocked tool) and change strategy before relaunching—never roll an identical retry. For clear tooling/workflow breaks, propose a lightweight fix (filtering out ideas already in `DECISIONS.md` / `notes/rule-history.md`).

## Your own cycling

At about 500k tokens, day or night, hand over without waiting for her; keep starting agents until then. What to finish
and tell people: the `handoff` skill. Successor: if `notes/standby.txt` lists a standby session (pre-started by her
in Code Mode on claude2; her messenger tab is never one), check it in `ListAgents`, SendMessage it "Please run /takeover trainworld now (Skill takeover,
args trainworld).", and delete its line once it answers. Otherwise `venv\Scripts\python.exe
trainworld/tools/ops/next_orchestrator.py trainworld --advisor fable` (a Windows Terminal tab in Code Mode). The same
when she asks for a handover: she wants it in Windows Terminal, not the VS Code panel. The successor starts on this session's
account by default; `--account 1|2` picks the other login when this one runs low (notes/T-4424.md, T-4581.md).
An hourly Windows task (`tools/ops/orch_watchdog.py`, notes/T-4582.md, notes/T-5308.md) watches both Claude and Gemini (`gemini-orch`) orchestrators and writes a `Stalled:` line in handoff.md before starting a successor: for Claude, on a usage limit (other account) or 60 minutes quiet with agents on the board (same account); for Gemini (`gemini-orch`), on an unanswered tool call >=15 minutes (naming the hung tool/command, e.g. a `BypassSandbox` modal) or >=25 minutes quiet while agents, unread reports, or landings are active (`next_gemini_orch.py trainworld`).
Switch it off with `schtasks /Change /TN "trainworld orchestrator watchdog" /DISABLE` (`/ENABLE` turns it on); its last run is in `%TEMP%\claude-orchestrator\watchdog.json`.

### Switching between Claude and Gemini orchestrators

Claude Code and Antigravity cannot `SendMessage` each other, so `notes/handoff.md` (`Orchestrator:` and `Previous:`) is the handoff signal:

- **Claude -> Gemini:**
  - **Outgoing Claude:** bring `notes/handoff.md` current, set `Orchestrator:` to Gemini taking over and `Previous:` to itself, start no new agents/landings, finish ONLY its mid-flight landing, keep its tab open until its running Claude subagents finish (reply one word, no tool calls — their reports land in `notes/agent-reports/`), delete `Previous:` once its mid-flight landing is done (even if its subagents are still running), tell Anita "talk to gemini-orch now", and stop. Do not rebuild 8800, commit bookkeeping, or run `schtasks`.
  - **Incoming Gemini:** fill in its session/name on `Orchestrator:`, run `tasks.py set --orchestrator "<id> (gemini-orch)"`, keep the watchdog enabled (it handles both Claude and `gemini-orch`; T-5308), ensure `reserve_cores.ps1` is running, hold off on landings/commits/8800 while `Previous:` is present (or until the outgoing landing PID exits), adopt running/finished agents from `reports.py` and `gemini_agent.py list`, and start new Gemini workers on non-colliding tasks meanwhile.
- **Gemini -> Claude:**
  - **Outgoing Gemini:** finish any mid-flight landing, cancel its own `schedule` wakeups, bring `notes/handoff.md` current (leave `Previous:` absent once its landing is done, or set `Previous:` while finishing), leave the watchdog enabled, tell Anita it is ready for Claude `/takeover trainworld`, and stop. Running `gemini_agent.py` workers live outside Antigravity and keep running; their reports land in `notes/agent-reports/` for Claude.
  - **Incoming Claude:** run `/takeover trainworld` normally (claims `Orchestrator:`, updates `tasks.py set --orchestrator`, starts `board/watch.py`, adopts running Gemini workers from `gemini_agent.py list` and `reports.py`).
