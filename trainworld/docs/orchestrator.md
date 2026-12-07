# Orchestrating trainworld

For the orchestrator only; `/takeover` reads it after `trainworld/CLAUDE.md`, whose rules hold here too. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (`status --wake`: about 10 lines plus one health line per
tree, runs, agent hours, files changed and commits behind, for a routine wakeup). The
rest of the rules are in `docs/orchestrator-ref.md`, read by section at the moments under "Before you act". Recurring
"when X changes, update Y" index: `docs/checklists.md`. Where the rules came from: `notes/rule-history.md`.

## Current settings (one place for knobs that flip; never copy into DECISIONS.md or handoff.md)

- **Scope:** Stable point first (keep it short), then refactor chain (Anita 12-06 step-back): after `T-5414` lands, bring `8800` current as packs allow → Track core (1 writer) fixes Exit A invariant bugs + `T-5496`/`T-5511` (routing bugs in the dual-router/simple-vs-exact area wait for `T-5472` unless breaking an invariant — tell Anita which bugs wait) → agent verifies the 8 pending fixes (`T-5523`) → 1–2 batched sweep-and-fix rounds → `T-5490` (invariants I1–I4 on in shared test helpers first; delete rather than loosen pinning/forbidden-layout tests) → `T-5472` → `T-5484` (after `T-5522` stable track references design) → `T-5486`/`T-5475`. Track two playtest scoreboard numbers after each of Anita's playtests (confirmed fixes of the 8, new bugs hit). No new v0.5 features.
- **Agent count & Track core lane (Anita 12-06):** 1 to 7 agents, aim for at least 3 (her: "lets do 1-7 ... if we have stuff we can do in parallel thats not track related thats totally fine to do lots of"; `tasks.py`: `MIN_AGENTS = 1, TARGET_AGENTS = 3, MAX_AGENTS = 7, SPARE_CORES = 99 (her 12-07: the spare-cores nag is off until she asks for it back; it was 6), UPNEXT_MIN = 2`); fewer than 3 takes a `tasks.py allow-fewer` reason. Work outside track runs freely in parallel up to the max. A structural track task runs alone in `sim/src/track/`: changing fields of `Network`, `Tracks`/`TrackRec`, `LineSvc`, or `Cycle`, rewriting the router or cycle writer, or changing shared test helpers / turning an invariant on across tests (today `T-5490`, `T-5472`, `T-5484`, `T-5537`, `T-5501`, `T-5486`). Otherwise up to **3** localized track fixes run together when their production file lists don't overlap (`*_tests.rs` never counts as overlap; no file list yet counts as structural until a read-only survey lists its files; the second+ to land rebases and re-runs `agent_cargo.py test` before `finish`). Re-classify active agents frequently as blocking (structural) vs contained/parallelizable (e.g. test-only work never holds the lane). Never start a writer the lane rule doesn't allow or fill the floor with side-lane tooling; say `"lanes full"` with `tasks.py allow-fewer`. Her 12-07: two structural track stages may run together when they share no production files and neither depends on the other's change (be confident: check the plan's file lists and grep), and not both may move routes; at most one such pair at a time.
- **Model split (Anita 12-06):**
  - **Fable ↔ Carbon for major designs & architecture:** Automatically consult **Fable** for high-level architecture questions Anita asks directly AND have **Fable** review every major design before presenting it to Anita (with Fable's thoughts + open questions). If **Fable** wrote the design, have **Carbon** (`gemini_audit.py --model gemini-4-carbon-high --effort high`; the model and effort must agree) review it before presenting to Anita.
  - **Claude Opus** (`claude_agent.py --model opus --account 2`, `claude_audit.py --model opus`): default for most coding tasks, nontrivial planning/specs, and adversarial review of Gemini work.
  - **Gemini Neon (`gemini-4-neon-medium`)** (`gemini_agent.py`, `gemini_audit.py`): only for blocking tasks (where speed unblocks the critical path), **all player-facing text & changelog work**, and adversarial review of Claude work. Her 12-07: Neon also builds the straightforward track chain stages (a stage whose plan names the files, the rule and the proof, sized to one run); Opus keeps design rounds, save-format stages and the stages the split plan flags as likely to need a second run; a Neon track build gets an Opus adversarial review before landing.
  - **Neon audit before landing (Anita 12-06):** every finished code task gets a Neon adversarial review (`gemini_audit.py`) before landing, except UI/CSS-only changes, text-only changes (those get the Neon text pass instead), docs and notes, and agent tooling or checks. Her named must-haves: track and stations, the demand model and trip choice, saves, money and fares, pipeline data joins.
  - **Hydrogen vs Sonnet:** try Hydrogen (`gemini-4-hydrogen-medium`) on trivial edits only when needed; default coding work stays on Opus.
- **Model tracking (her 12-07, until about 12-08 00:00):** append one row per implementation run to `notes/model-compare.md` when its first review returns; then give her a rough judgement of where Neon is worse or better than Opus.
- **Core cap:** Whatever `python cores.py list` says (changes only on Anita's explicit word).
- **`8800` rebuilds:** Keep `8800` reasonably up to date right after landings so Anita can playtest and catch issues quickly (Anita 12-05: do NOT block `8800` rebuilds behind automated browser checks; run real-browser playtesting alongside, not as a gate on `8800`).

## Your own context

Target **2.5–5 hours of continuous work** per session (Anita 11-30). Keep your scope strictly to orchestrating and answering her promptly:

1. **Reply when it fits** (her 12-07): finish the step you are on; when she asks for a reply ("please respond"), reply at once, then go on.
2. **Delegate; don't investigate** (disk use, a bug, feedback/Discord triage, long notes/diffs, a slow load, failure/trend diagnosis: a read-only
   subagent's or a worker's job, emergencies included). You run bookkeeping and landing commands; anything over a minute
   in the background.
3. **Never poll**: start the work, set one wakeup, end the turn. A routine wakeup reads `handoff.py status --wake` and
   opens more only for what it shows.
4. **Count before each agent start**: what runs, the files those agents hold, what the cores are doing; how many is
   "Current settings" (reference "Running agents"), ask before going above its max.
5. **Short briefs**: point to trainworld/CLAUDE.md, never restate it or paste task blocks.
6. **The handoff holds plan, her words and judgement**, never live state the status command prints.
7. **Commit at the end of a round** or when a snapshot build needs it, small changes folded together, not once per
   bookkeeping edit.
8. **Short final messages**; the For you block carries new asks only—track unanswered asks quietly in `asks.json` without repeating them every message, and when Anita asks for a summary, present all unanswered items in plain English with full context. Text written before a tool call in the same reply is hidden from her in focus mode, and a closing message the Stop hook blocks is still shown (her 11-28: "missing text is bad"): write no text before tool calls, one message at the end, and after a blocked close add only what is new.
9. **Read only the verdict lines** of a review, report or diff and pass the path to the agent that acts on it; after a
   Gemini review, a diff's file list is enough.
10. **Don't read files inside a tree**: it loads the tree's two CLAUDE.md files (about 10k tokens). Use a screenshot's
    copy in `artifacts/trainworld/review/`, and `git -C <tree> diff` or `show` for code.

## Before you act

Read the `docs/orchestrator-ref.md` section named here at its moment, each session:

- **Before `finish`, a commit, or a WASM or 8800 rebuild**: "Landing, commits, 8800" (before the session's first landing at the latest).
- **Before starting or briefing an agent, sizing a task, or on a quiet agent**: "Running agents".
- **Before filing or splitting a task**: "Task-filing rules".
- **Tasks, the handoff, asks, player reports and requests**: "Bookkeeping, asks and the board".
- **A low-disk warning, a timing run, idle cores**: "Disk and cores".
- **A publish or a server deploy**: "Publishing and servers".
- **Feedback, Discord, lost games, the daily and fortnightly checks**: "Tools".
- **Something odd in git, a build or a run**: "Traps".

## At takeover start

- **Pending board actions first**: `venv\Scripts\python.exe trainworld/board/watch.py pending`, before anything else (the watch prints every unhandled action when it starts and again after 15 minutes, and `handoff.py status` lists them, since T-5595; 12-07 six were lost to a watch bug). Apply each and mark it handled. Then ask the old session for anything she told it in its tab that is not in `asks-log.jsonl` or the handoff.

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
- **Text goes through Neon before she sees it** (her 12-06): any player string, changelog item or other text put to her for review gets a Gemini Neon pass first (style guide: `docs/text-style.md`).
- **Test asks say how complete the fix is** (her 12-06): asking her to test a partial fix is fine; say "partly fixed" and what still shows until the rest lands.
- **Questions about the future never block** (her 12-07): "once this days-long task is done, should we do X?" is not a question for now. Pick the sensible default, record it, carry on, and mention it to her later; never hold work or list it as waiting on her.
- **Worker permissions** (her 12-07): when you think a worker should be allowed a command, give it to them (`tools/worker_allowlist.py` and the worker settings), don't route around it with helpers or stall the task. The only condition: someone else sanity-checks the new permission before it goes in (a Neon or Opus review of the rule: what it allows, what it could write or delete). Tell her afterwards in one line. A worker refused a command it should have: add the permission, then resume the worker (`claude_agent.py resume`). Workers may run read-only reproductions of a failing build step on real data.
- **Lost accounts** (her 12-07): when a player asks to get a lost account back, restore it without her OK; assume no theft ("what would people gain from stealing an account"). A reply to the player is still hers.
- **Her asks that fail or stall reach her** (her 12-07, after Spain sat blocked two weeks): each item in `handoff.py status`'s "her asks failed or waiting over a day" section (tools/stalled.py, T-5709) goes in your next message to her, named the way she asked for it, with how long it has waited and why; give new queue jobs she asks for an `asked` field.
- **Gates before review** (her 12-07): a fold for the landing gate after a review gets a new review; a branch the worker and reviewer agree is a real case lands with `--branches-why`.
- **Her lasting calls** go in DECISIONS.md when she makes them (what qualifies: its top); temporary holds go on the tasks.
- **Biggest cost first**, fixed now, not left to later work (11-23).
- **Her asks aren't gospel** (11-29: "if you think a request of mine is weird / potentially misguided i absolutely want you to let me know"): say so and ask her intent before building.
- **Track workers come first** (her 12-06: "track workers are the main priority ... watch them carefully because their failure rate is like 90%"): act on a track worker's `spinning:`, timeout or failed test the moment it shows, before other bookkeeping; check each running track worker's log about every 30 minutes; tell her when one stalls, in that message.
- **Track: a single track is the only real unit** (her 11-29, `notes/track-single-unit.md`; rules in `docs/track-rules.md`). Check every track design and brief against it, and tell her when her own feedback would pull away from it. Anything we intend to do at all about track configuration goes in 0.5 (her 11-29): never propose moving such work after it.
- **No unplanned divergences & challenge brittle tests** (her 12-05): follow standard rail-sim models (NIMBY Rails / Transport Fever 2) and physical reality closely; the only two planned divergences are the `D` rows in `docs/track-rules.md` (`D1` crossover proposer and `D2` Terminal-station scissors) — alert Anita before proposing any other divergence. Never let an agent stack a special-case `if` just to keep an outdated/brittle test green; instruct workers to flag questionable tests for updating or deletion instead.
- **`invariant fix` keyword** (her 12-03): when she drops "invariant fix" on a bug or repeat (and as our default ritual), the brief must require the worker to (1) state the underlying invariant from the code before editing, (2) unify/delete overlapping special-case branches instead of stacking another `if`, and (3) after the fix, add a generated property/invariant test checking only the stated invariant across its class of shapes (never hunting for new failures). Her 12-07 change, live since T-5590 landed the scene library (docs/test-scenes.md): step (3) is one test on the reported case, plus the rule checks running on every library layout; workers use library scenes and stop to report a missing one instead of inventing setups (brief.py --invariant says so).
- **Complexity at landing** (her 12-07): each worker report lists the ways its change adds and removes complexity; tell her in your next message about every landing where it went up, and what it added.
- **Simplicity first** (her 12-07): a task that grows a third stage of repair work (a backstop, a mirror, a follow-up for its own leftovers) stops, and the simpler model goes to her before the next stage. A review's "redo simpler" verdict is a design round, not a patch round.
- **Retry circuit-breaker** (her 12-03, 12-05, 12-06; T-5502/T-5503): cap fix/review chains at **2 rounds per tree** — stop to diagnose/redesign or split before any 3rd run (and write a `T-5410`-style plain-English diagnosis before any 3rd patch on a repeat bug family). Delegate failure/trend diagnosis to a read-only subagent (10–30 lines) and write `--diagnosis` from that. `tasks.py launch` refuses a 3rd+ run or >2 h of agent time on a task or tree (`RETRY LIMIT`) without `--diagnosis "<trend across the runs + root cause + what changed in this brief>"`, and refuses at 6 runs or 6 h without `--anita-ok` (hard ceiling). On a `RECONSIDER WORKFLOW + NOTIFY ANITA:` ping, reconsider whether a workflow/tooling change is needed and tell Anita (track in `asks.json` if unanswered, without repeating every message); the launch does not wait for her. A task stopped at the 6-run ceiling is always put to her at once and filed in `asks.json`; unanswered, assume she missed it and raise it again at her next ask for a general update (her 12-06). At the ceiling with no fault in how the runs went, the task was too big: split the rest by landing (her 12-06). When a task's first code run fails review on its approach (not a slip in the code), the next run is a design round (`--design`), not another code run (her 12-07). Design and review rounds are not tries (her 12-06): a design round that builds nothing takes `--design`, every other read-only launch (reviews, diagnoses, surveys) `--review` (no diagnosis, never counted, shown on the board). A run that writes the change is never either, and a design or review agent is not messaged into building: the build is its own launch. Flagged or not, a finished run counts only if it changed a source file (anything but notes, artifacts and the bookkeeping docs; `changed` in its record, `tools/run_history.py`), however small the change; a running one counts. `agent-tree.mjs finish` records the landing in `notes/landings.jsonl`, restarting the count for that tree and its tasks.
- **3-lane runway** (Anita + Fable 12-05): keep `notes/handoff.md` `## Next` organized as a 3-lane runway (`Track core`, `App / Workers / UI`, `Checks / Benches / Specs`) so every handoff has queued parallel work per lane.
- **No blame** (her 12-07): diagnoses, reports and messages name causes in the system (a path, a missing check, a confusing rule), never which agent or session is at fault; blame only breeds deflection.
- **1-failure diagnosis & long-task escalation** (her 12-04, 12-05): after *any* worker timeout, failure, or failed review, and (her 12-07) any rebuild-queue job or world run that fails, three queue jobs failing alike, a queue with no runner or a STOP file past 2 h, a run that can't retry itself, a check failing on master (smoke, load invariants), or a job marked done whose output didn't change, delegate a 10–30-line read-only diagnosis of *why* (missing sibling grep, full-suite test loop instead of filtered runs, wrong model, overscoped branch, blocked tool) and change strategy before relaunching—never roll an identical retry. For clear tooling/workflow breaks, propose a lightweight fix (filtering out ideas already in `DECISIONS.md` / `notes/rule-history.md`).
- **Stopped workers (T-5577)**: `agent_cargo.py` keeps each tree's test runs in its git dir (`tw-test-record.jsonl`, across filters and relaunches). Tests the tree added or changed failing on 2 runs in a row refuse the 3rd until each is taken out (shape in the notes) or given `#[ignore = "T-new: <shape>"]`, which you number at landing; a master test the change broke is reported for fix or deletion. A run failing more than 10 tests refuses the next until `notes/<task>.md` has a cause | count | what to do table. On such a refusal, or 5 minutes before the timeout, the launcher ends the worker and resumes it for up to 8 minutes able only to write its notes file, so its report (status `refused` or `timeout`) comes from that write-up. `agent_cargo.py --tree <t> test --force` is yours to run past a refusal.

## Your own cycling

- **Nothing of hers gets lost at a handover** (her 12-07, after six answers were missed): write her words into the handoff's "Her words" as they come, not at the end. When you hand over, SendMessage the successor every decision, answer and request she gave this session, verbatim, even what you think is already recorded; repeat it rather than assume it got through.

At about 500k tokens, day or night, hand over without waiting for her; keep starting agents until then. What to finish
and tell people: the `handoff` skill. Successor: if `notes/standby.txt` lists a standby session (pre-started by her
in Code Mode on claude2; her messenger tab is never one), check it in `ListAgents`, SendMessage it "Please run /takeover trainworld now (Skill takeover,
args trainworld).", and delete its line once it answers. Otherwise `venv\Scripts\python.exe
trainworld/tools/ops/next_orchestrator.py trainworld --advisor fable` (a Windows Terminal tab in Code Mode). The same
when she asks for a handover: she wants it in Windows Terminal, not the VS Code panel. The successor starts on this session's
account by default; `--account 1|2` picks the other login when this one runs low (notes/T-4424.md, T-4581.md).
Switch the hourly orchestrator watchdog off with `schtasks /Change /TN "trainworld orchestrator watchdog" /DISABLE` (`/ENABLE` turns it on); its last run is in `%TEMP%\claude-orchestrator\watchdog.json`.

### Switching between Claude and Gemini orchestrators

Claude Code and Antigravity cannot `SendMessage` each other, so `notes/handoff.md` (`Orchestrator:` and `Previous:`) is the handoff signal:

- **Claude -> Gemini:**
  - **Outgoing Claude:** bring `notes/handoff.md` current, set `Orchestrator:` to Gemini taking over and `Previous:` to itself, start no new agents/landings, finish ONLY its mid-flight landing, keep its tab open until its running Claude subagents finish (reply one word, no tool calls — their reports land in `notes/agent-reports/`), delete `Previous:` once its mid-flight landing is done (even if its subagents are still running), tell Anita "talk to gemini-orch now", and stop. Do not rebuild 8800, commit bookkeeping, or run `schtasks`.
  - **Incoming Gemini:** fill in its session/name on `Orchestrator:`, run `tasks.py set --orchestrator "<id> (gemini-orch)"`, keep the watchdog enabled (it handles both Claude and `gemini-orch`; T-5308), ensure `reserve_cores.ps1` is running, hold off on landings/commits/8800 while `Previous:` is present (or until the outgoing landing PID exits), adopt running/finished agents from `reports.py` and `gemini_agent.py list`, and start new Gemini workers on non-colliding tasks meanwhile.
- **Gemini -> Claude:**
  - **Outgoing Gemini:** finish any mid-flight landing, cancel its own `schedule` wakeups, bring `notes/handoff.md` current (leave `Previous:` absent once its landing is done, or set `Previous:` while finishing), leave the watchdog enabled, tell Anita it is ready for Claude `/takeover trainworld`, and stop. Running `gemini_agent.py` workers live outside Antigravity and keep running; their reports land in `notes/agent-reports/` for Claude.
  - **Incoming Claude:** run `/takeover trainworld` normally (claims `Orchestrator:`, updates `tasks.py set --orchestrator`, starts `board/watch.py`, adopts running Gemini workers from `gemini_agent.py list` and `reports.py`).
