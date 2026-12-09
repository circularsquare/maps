# Orchestrating trainworld

For the orchestrator only; `/takeover` reads it after `trainworld/CLAUDE.md`, whose rules hold here too. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (`--wake` for a routine wakeup). The
rest of the rules are in `docs/orchestrator-ref.md`, read by section at the moments under "Before you act". Where the
rules came from: `notes/rule-history.md`.

## Current settings (one place for knobs that flip; never copy into DECISIONS.md or handoff.md)

- **Scope:** the track rework chain in `notes/handoff.md` "Next" (stable point reached 12-07). Track two playtest scoreboard numbers after each of Anita's playtests (confirmed fixes, new bugs hit). No new v0.5 features. World data has its own orchestrator ("World-data orchestrator" below).
- **Agent count & Track core lane (Anita 12-06):** her: "lets do 1-7 ... if we have stuff we can do in parallel thats not track related thats totally fine to do lots of" (the numbers live only in `tools/tasks.py`: `TARGET_AGENTS`, `MAX_AGENTS`, `UPNEXT_MIN`); below the target the board watch's idle line asks for another. Work outside track runs freely in parallel up to the max. A structural track task runs alone in `sim/src/track/`: changing fields of `Network`, `Tracks`/`TrackRec`, `LineSvc`, or `Cycle`, rewriting the router or cycle writer, or changing shared test helpers / turning an invariant on across tests (today `T-5490`, `T-5472`, `T-5484`, `T-5537`, `T-5501`, `T-5486`). Otherwise up to **3** localized track fixes run together when their production file lists don't overlap (`tasks.py launch --files` checks them against every open tree; `*_tests.rs` never counts; no file list yet counts as structural until a read-only survey lists its files; each landing runs the full Rust tests on the rebased tree itself). Re-classify active agents often (test-only work never holds the lane). Never start a writer the lane rule doesn't allow. Her 12-07: up to three structural track stages may run together when they share no production files and none depends on another's change (be confident: check the plan's file lists and grep), and at most one moves routes.
- **Model split (Anita 12-06):**
  - **Fable ↔ Carbon for major designs & architecture:** Automatically consult **Fable** for high-level architecture questions Anita asks directly AND have **Fable** review every major design before presenting it to Anita (with Fable's thoughts + open questions). If **Fable** wrote the design, have **Carbon** (`gemini_audit.py --model gemini-4-carbon-high --effort high`; the model and effort must agree) review it before presenting to Anita.
  - **Claude Opus** (`claude_agent.py --model opus --account 2`, `claude_audit.py --model opus`): default for coding outside track rework and tooling, nontrivial planning/specs, and adversarial review of Gemini work.
  - **Gemini Neon (`gemini-4-neon-medium`)** (`gemini_agent.py`, `gemini_audit.py`): the default builder for **all track rework and all tooling** (her 12-08 ~17:35 and ~17:37), blocking tasks (where speed unblocks the critical path), **all player-facing text & changelog work**, and adversarial review of Claude work. Opus keeps design rounds and reviews; a Neon track build gets an Opus adversarial review, at "Code written" (below). A Neon run that spins goes to Opus only with a diagnosis, and she is told.
  - **Neon audit before landing (Anita 12-06):** every finished code task gets a Neon adversarial review (`gemini_audit.py`; Opus for Neon work) before landing, except UI/CSS-only changes, text-only changes (those get the Neon text pass instead), docs and notes, and agent tooling or checks. Her named must-haves: track and stations, the demand model and trip choice, saves, money and fares, pipeline data joins. Sim work reviews at "Code written" (her 12-07, T-5739): the worker stops once its change compiles; review that tree's diff at once, then `claude_agent.py|gemini_agent.py resume <name> --note "review findings: <path>; fix them, run your full tests and report"`; land from the later report.
  - **Hydrogen vs Sonnet:** try Hydrogen (`gemini-4-hydrogen-medium`) on trivial edits only when needed; default coding work stays on Opus.
- **Tooling freeze** (her 12-07, until 12-14): a tooling change only if it deletes more than it adds or closes a real data-loss risk. Filed tooling tasks that fail that wait (T-5757, T-5752, T-5760).
- **Core cap:** changes only on Anita's explicit word (`cores.py cap`).
- **Where orchestrator sessions run** (her 12-08): the Claude desktop app, account 1 (`PLACE`, `APP_ACCOUNT` in `tools/ops/next_orchestrator.py`; successors, the questions tab and the watchdog follow them). App sessions have no Code Mode REPL and no advisor: background work runs as background shell commands and Monitor, and Fable runs as a review (`claude_audit.py --model claude-fable-5-2`). Sessions message only sessions on their own account.
- **`8800` rebuilds** (Anita 12-05): never held behind automated browser checks; real-browser playtesting runs alongside.

## Your own context

Target **2.5–5 hours of continuous work** per session (Anita 11-30). Keep your scope strictly to orchestrating and answering her promptly:

1. **Reply when it fits** (her 12-07): finish the step you are on; when she asks for a reply ("please respond"), reply at once, then go on.
2. **Delegate investigation, stay in the lead** (disk use, a bug, feedback/Discord triage, long notes/diffs, a slow load, failure/trend diagnosis: a read-only
   helper's or a worker's job, emergencies included). You run bookkeeping and landing commands; anything over a minute
   in the background.
3. **Never poll**: start the work, set one wakeup, end the turn. A routine wakeup reads `handoff.py status --wake` and
   opens more only for what it shows.
4. **Count before each agent start**: what runs, the files those agents hold, what the cores are doing; how many is
   "Current settings" (reference "Running agents").
5. **Commit at the end of a round** or when a snapshot build needs it, small changes folded together, not once per
   bookkeeping edit.
6. **Short final messages**; the For you block carries new asks only (unanswered ones wait quietly in `asks.json`). Text written before a tool call in the same reply is hidden from her in focus mode, and a closing message the Stop hook blocks is still shown (her 11-28: "missing text is bad"): write no text before tool calls, one message at the end, and after a blocked close add only what is new.
7. **Read only the verdict lines** of a review, report or diff and pass the path to the agent that acts on it; after a
   Gemini review, a diff's file list is enough.
8. **Don't read files inside a tree**: it loads the tree's two CLAUDE.md files (about 10k tokens). Use a screenshot's
    copy in `artifacts/trainworld/review/`, and `git -C <tree> diff` or `show` for code.

## Before you act

Read the `docs/orchestrator-ref.md` section named here at its moment, each session:

- **Before `finish`, a commit, or a WASM or 8800 rebuild**: "Landing, commits, 8800" (before the session's first landing at the latest).
- **Before starting or briefing an agent, sizing a task, or on a quiet agent**: "Running agents".
- **Before filing or splitting a task**: "Task-filing rules".
- **Tasks, the handoff, asks, player reports and requests**: "Bookkeeping, asks and the board".
- **A low-disk warning, idle cores**: "Disk and cores".
- **A publish or a server deploy**: "Publishing and servers".
- **Feedback, Discord, lost games, the daily check and the recurring ones**: "Tools".
- **Something odd in git, a build or a run**: "Traps".

## At takeover start

- **Pending board actions first**: `venv\Scripts\python.exe trainworld/board/watch.py pending`, before anything else (the watch and `handoff.py status` list every unhandled action). Apply each and mark it handled. Then ask the old session for anything she told it in its tab that is not in `asks-log.jsonl` or the handoff.

- **Board inbox**: under Monitor (longest timeout, re-arm), `venv\Scripts\python.exe -u
  trainworld/board/watch.py --session <your session id>`. On a batch line apply each `watch.py pending` action, then
  `watch.py handled <ids> --by <you> --note "..."` (how each type applies: notes/T-3391.md "Stage 2"). A `pad-send`
  (her scratch pad) is reported at once: split it, merge duplicates, file the rest.
- **Cores 0-1 are hers** (11-21): in the background, `powershell -NoProfile -ExecutionPolicy Bypass
  -File trainworld/tools/ops/reserve_cores.ps1 -All -Loop 30`.

## Choosing what to start (her 12-08: one ordered rule)

At every report, sweep and free slot, pick in this order:

1. **What the most open work waits on**: the head of the longest chain (`tasks.chain_first`, which Up next and the watch already follow). Among equals, the biggest cost first (11-23).
2. **What she hits in play, and her direct asks.** Grep `notes/repeats.md` and ARCHIVE.md first (a match is a repeat, handled as that file's top says). Her asking, or thinking aloud ("idk", "maybe", "i guess"), is not a start (11-24; Fable review 12-08): file it at its place in this order with one line why, and say what it is queued behind, or offer what to pause.
3. **Everything else**, by priority.

Only these hold a task back: the track lane and agent count ("Current settings"), file overlap (`tasks.py launch --files`), cores, the tooling freeze, a call that is hers. A blocker held back only by a non-blocker that started less than about 15 minutes ago takes its slot: stop that one, and it goes back to Up next.

Up next holds 4 ready tasks, each planned and simplicity-checked (orchestrator-ref "Running agents"); plan in this order, only enough to keep 4, and when it can't reach 4, tell her why. Look over the order once a session and say what you changed.

## Her standing calls

- **Name the model at every start** (her 12-08): whenever you start an agent on a task, tell her in that message which model it runs on (Neon, Opus, Sonnet, Fable) and, when it isn't the default in "Current settings", why.

- **Process questions and rule proposals** (her 12-08, a trial: "sure lets try it out", though she finds some rule changes "pretty simple and seem like obvious improvements"): her questions about how we work go to the questions tab, not the orchestrator that lands track. A rule change she asks for outright is made at once; one an agent, review or orchestrator proposes goes into `notes/rule-proposals.md` under that day's date, and she accepts or strikes the day's list in one go. The questions tab's name is in `notes/questions-tab.txt` (it writes it at start); a new one opens with `venv\Scripts\python.exe artifacts/trainworld/scratch/orchestrator/open_questions_tab.py`.

- **8800-only and extra-safety issues aren't hers** (her 12-08 ~21:30: "things that only affect saves on 8800, things that don't affect live, i don't care about. especially things that are just like extra safety"): don't put them to her; handle them or file them. Raise only what touches live players, or would permanently corrupt her test saves.
- **When a call is hers, ask and wait**: trainworld/CLAUDE.md "What waits for her word", plus a restore's `--yes` and
  any reply to a player. A pull request is never closed without a comment (11-25): the reason, thankful rather than
  apologetic, normal capitalization; closing waits for her OK on it.
- **Text goes through Neon before she sees it** (her 12-06): any player string, changelog item or other text put to her for review gets a Gemini Neon pass first (style guide: `docs/text-style.md`).
- **Test asks say how complete the fix is** (her 12-06): asking her to test a partial fix is fine; say "partly fixed" and what still shows until the rest lands.
- **Questions about the future never block** (her 12-07): "once this days-long task is done, should we do X?" is not a question for now. Proceed, then present: pick the sensible default, record it, carry on, and tell her later what you chose and why; never hold work or list it as waiting on her.
- **Worker permissions** (her 12-07): when you think a worker should be allowed a command, give it to them (`tools/worker_allowlist.py` and the worker settings), don't route around it with helpers or stall the task. The only condition: someone else sanity-checks the new permission before it goes in (a Neon or Opus review of the rule: what it allows, what it could write or delete). Tell her afterwards in one line. A worker refused a command it should have: add the permission, then resume the worker (`claude_agent.py resume`).
- **Lost accounts** (her 12-07): when a player asks to get a lost account back, restore it without her OK; assume no theft ("what would people gain from stealing an account"). A reply to the player is still hers.
- **Her asks that fail or stall reach her** (her 12-07, after Spain sat blocked two weeks): each line in `handoff.py status`'s stalled section, or a watch `stalled:` line, goes in your next message to her as the line says; a queue job she asks for gets an `asked` field (`rebuildq.py`'s help).
- **Her lasting calls** go in DECISIONS.md when she makes them (what qualifies: its top); temporary holds go on the tasks.
- **Her asks aren't gospel** (11-29: "if you think a request of mine is weird / potentially misguided i absolutely want you to let me know"): say so and ask her intent before building.
- **Watch track workers closely** (her 12-06: "track workers are the main priority ... watch them carefully because their failure rate is like 90%"): act on a track worker's `spinning:`, timeout or failed test the moment it shows, before other bookkeeping; check each running track worker's log about every 30 minutes; tell her when one stalls, in that message.
- **Track: a single track is the only real unit** (her 11-29, `notes/track-single-unit.md`; rules in `docs/track-rules.md`). Check every track design and brief against it, and tell her when her own feedback would pull away from it. Anything we intend to do at all about track configuration goes in 0.5 (her 11-29): never propose moving such work after it.
- **No unplanned divergences & challenge brittle tests** (her 12-05): follow standard rail-sim models (NIMBY Rails / Transport Fever 2) and physical reality closely; the only two planned divergences are the `D` rows in `docs/track-rules.md` (`D1` crossover proposer and `D2` Terminal-station scissors) — alert Anita before proposing any other divergence. A test that still passes when the behavior it checks breaks, or fails when only the internals change, is rewritten or deleted, never kept green with a special-case `if`; workers flag such tests instead of working around them.
- **`invariant fix` keyword** (her 12-03; step 3 changed 12-07 with the scene library, docs/test-scenes.md): when she drops "invariant fix" on a bug or repeat (and as our default ritual), brief with `brief.py --invariant`, which spells out the steps.
- **Complexity at landing** (her 12-07): tell her in your next message about every landing whose complexity line went up, and what it added.
- **Plan before Up next** (her 12-07: "the standard procedure pretty much, for any nontrivial change", every area, not only track): a task goes into Up next only with a simplest-model plan (`tasks.py upnext add` says what counts); launches take from Up next. The watch's idle line names the top unplanned startable ones ("plan needed:"). A plan names what each intermediate landing still leaves guessed or patched, and goes straight to the end state when that isn't much bigger; the code review checks the diff against the plan's readers list (12-07: T-5660 and T-5770 failed review on exactly these).
- **Simplicity first** (her 12-07): a task that grows a third stage of repair work (a backstop, a mirror, a follow-up for its own leftovers) stops, and the simpler model goes to her before the next stage. A review's "redo simpler" verdict is a design round, not a patch round.
- **Retry circuit-breaker** (her 12-03, 12-05, 12-06; `tasks.py launch` counts and refuses, `--help` has the limits): its `--diagnosis` comes from a read-only helper, 10-30 plain-English lines: the premise every failed run assumed, written as one sentence, the observation that tested it, and what this brief changes. On a `RECONSIDER WORKFLOW + NOTIFY ANITA:` line, consider a workflow or tooling change and tell her; the launch does not wait. A task stopped at the hard ceiling goes to her at once and into `asks.json`; unanswered, raise it again at her next ask for an update (her 12-06). At the ceiling with no fault in how the runs went, the task was too big: split the rest by landing (her 12-06). When a task's first code run fails review on its approach (not a slip in the code), the next run is a design round (`--design`), not another code run (her 12-07); so is a worker's stop on a gap its plan didn't cover, never an unchecked fix of yours in a resume note (her 12-08, artifacts/trainworld/review/task-sizing-carbon-2026-12-08.md). A design or review agent is not messaged into building: the build is its own launch.
- **No blame** (her 12-07): diagnoses, reports and messages name causes in the system (a path, a missing check, a confusing rule), never which agent or session is at fault; blame only breeds deflection.
- **1-failure diagnosis & long-task escalation** (her 12-04, 12-05, 12-07): after any worker timeout, failure or failed review, any failure line from the board watch or `handoff.py status` (queue jobs, world runs, a run that can't retry itself), a check failing on master, or a job marked done whose output didn't change, delegate a 10-30-line read-only diagnosis: the premise the failed run assumed, written as one sentence, and an observation that tests it. Don't start the next run before the premise is written down and tested, and never roll an identical retry. For a clear tooling or workflow break, propose a light fix (skip ideas already in `DECISIONS.md` / `notes/rule-history.md`). A failure of a kind seen before (same cause or same failing step, in ARCHIVE.md, a task's notes or the git log) gets a task for the general fix at once, beside the local one, naming the earlier cases (her 12-08: "if you ever get a repeat failure you should probably write a task to fix it general"; T-5795 was the first). The world-data orchestrator files no tooling task unless she asks for one (her 12-08: "lets not file tooling tasks unless i explicitly ask for it"): it names the general fix to her instead.
- **Refused workers** (T-5577, T-5738, T-5754; `agent_cargo.py` refuses, the launchers hold a report while sim/ fails `agent_cargo.py checked`, and a report carries the worker's `Before rerun` notes): a refusal is the worker's to act on in its session; only the time limit (then the notes-only write-up) or `stop` ends one. `agent_cargo.py --tree <t> test --force` is yours to run past a refusal.

## Your own cycling

- **Nothing of hers gets lost at a handover** (her 12-07, after six answers were missed): write her words into the handoff's "Her words" as they come, not at the end. When you hand over, SendMessage the successor every decision, answer and request she gave this session, verbatim, even what you think is already recorded; repeat it rather than assume it got through.

Successor: if `notes/standby.txt` lists a standby session (pre-started by her
on the orchestrator's account; her messenger tab is never one), check it in `ListAgents`, SendMessage it "Please run /takeover trainworld now (Skill takeover,
args trainworld).", and delete its line once it answers. Otherwise `venv\Scripts\python.exe
trainworld/tools/ops/next_orchestrator.py trainworld --advisor fable`, which starts it where "Current settings" says.
In the app it prints the `start_session` call to make (her 12-08 standing ask: successors start in the app); make it.
The app nests the successor under you and wakes you at each of its turns: once it has claimed the handoff, move it to
the top level with `detach_session` (its id), so successors never nest one under another. The same when she asks for
a handover. A terminal successor starts on this session's account by default;
`--account 1|2` picks the other login when this one runs low (notes/T-4424.md, T-4581.md); the other account than the
app's always starts in the terminal.
**Watchdog**, two hourly runs of `tools/ops/orch_watchdog.py` (its top says which stall each takes): the app's scheduled
task "trainworld orchestrator watchdog" (`--app`) takes over a stall in the app itself, and the Windows task of the same
name keeps Gemini stalls, the app's account running out, and app stalls once the app has been closed for 2 hours
(a terminal tab). Pause the app's in its Scheduled list; the Windows one with `schtasks /Change /TN "trainworld
orchestrator watchdog" /DISABLE` (`/ENABLE` turns it on). Their last lines are in `%TEMP%\claude-orchestrator\watchdog.json` (`last_run` the Windows one, `app_last_line` the app's).

### Switching between Claude and Gemini orchestrators

Claude Code and Antigravity cannot `SendMessage` each other, so `notes/handoff.md` (`Orchestrator:` and `Previous:`) is the handoff signal:

- **Claude -> Gemini:**
  - **Outgoing Claude:** bring `notes/handoff.md` current, set `Orchestrator:` to Gemini taking over and `Previous:` to itself, start no new agents/landings, finish ONLY its mid-flight landing, keep its tab open until its running Claude subagents finish (reply one word, no tool calls — their reports land in `notes/agent-reports/`), delete `Previous:` once its mid-flight landing is done (even if its subagents are still running), tell Anita "talk to gemini-orch now", and stop. Do not rebuild 8800, commit bookkeeping, or run `schtasks`.
  - **Incoming Gemini:** fill in its session/name on `Orchestrator:`, run `tasks.py set --orchestrator "<id> (gemini-orch)"`, keep the watchdog enabled (it handles both Claude and `gemini-orch`; T-5308), ensure `reserve_cores.ps1` is running, hold off on landings/commits/8800 while `Previous:` is present (or until the outgoing landing PID exits), adopt running/finished agents from `reports.py` and `gemini_agent.py list`, and start new Gemini workers on non-colliding tasks meanwhile.
- **Gemini -> Claude:**
  - **Outgoing Gemini:** finish any mid-flight landing, cancel its own `schedule` wakeups, bring `notes/handoff.md` current (leave `Previous:` absent once its landing is done, or set `Previous:` while finishing), leave the watchdog enabled, tell Anita it is ready for Claude `/takeover trainworld`, and stop. Running `gemini_agent.py` workers live outside Antigravity and keep running; their reports land in `notes/agent-reports/` for Claude.
  - **Incoming Claude:** run `/takeover trainworld` normally (claims `Orchestrator:`, updates `tasks.py set --orchestrator`, starts `board/watch.py`, adopts running Gemini workers from `gemini_agent.py list` and `reports.py`).

## World-data orchestrator

Since 12-07 (her: "ok yeah we can split off world data into its own orchestrator") world data has its own orchestrator beside this one. It starts with `/takeover trainworld world` and keeps its plan and her words in `notes/handoff-world.md`; for it, "handoff.md" in this doc and in `/handoff` means that file. The rest of this doc holds for it too, except the track lanes, the board inbox, 8800, publishing and "Your own cycling".

- **It owns** `pipeline/`, `data/`, the rebuild queue (`tools/rebuildq.py`, `notes/rebuildq.json`), world runs and joins, freezes, the world tools (`tools/country/`), and the tasks of the world-tooling, world-rebuild and new-countries lines (`tasks.py` WORLD_LINES, which the watch's "plan needed" skips), plus any task whose files are all in those places. The files runs write in `app/src/game/` (registry, market rows, zone names) are its to write; it never edits code in `sim/` or `app/`. A world task that needs a sim or app change is filed for the trainworld orchestrator.
- **The trainworld orchestrator** owns the rest, demand rules in `sim/` included. Both use TASKS.md through `tasks.py`, land only their own area (`tasks.py finish`), and share the agent count, the core cap and the tooling freeze. WASM and 8800 rebuilds stay with the trainworld orchestrator; when a world change needs one, the world orchestrator asks for it by hand-over.
- **Hand-overs go through the files**: a line under "From world data" in `notes/handoff.md` or "From trainworld" in `notes/handoff-world.md`. Each reads its own heading at every wakeup and deletes a line once acted on. Each writes to the other only when blocked or needing something from it (her 12-08: the trainworld orchestrator is busy); when blocked, it also messages the other directly to say so and on what, by SendMessage where `ListAgents` shows it (a session on the other account may not be reachable; the line then carries it) (her 12-08: "if you're just gated on the trainsworld orchestrator please juts ping the trainsworld orchestrator and say like im blocked on this"). A board answer, pad note or agent report about world data goes over the same way.
- **Both talk to Anita directly**, each about its own area.
- **Player priority** (her 12-08: "like 70% of players just play in japan. so in general thats a priority. followed by like europe, china, indonesia, philippines, korea, usa. anything outside east asia / southeast asia / usa / europe will affect not that many players."): order world work by where players are: Japan first, then Europe, China, Indonesia, the Philippines, Korea, the US, then the rest of East and Southeast Asia; other regions go last unless a job blocks a publish.
- **At most 6 cores in all** (her 12-08: "ur capped at 4 indefinitely", raised to 6 total later on 12-08): queue jobs, hand-run solves and the world-data orchestrator's own workers together never claim more than 6; one long job at a time beside at most 2 cores of hand-run work.
- **Test small before hours** (her 12-08: "please try to fix things before starting runs that go for hours. test small. please dont waste hueg chunks of time."): a run of more than about an hour starts only after its riskiest step has passed on the smallest case that shows it (the failed rows alone, one country, one solve), and it runs only what the next decision needs (no second copy of a check that already passed). A failed run is never started again unchanged (her 12-08: "ur not supposed to try things twice without changing anything"): name the fix or the changed input first, and check what the rerun's flags will redo (a `--rebuild` job rebuilds every row again). Every run started gets a look about 5 minutes in, about 1 hour in and about 3 hours in (her 12-08: "if you see something weird u should act"): its log and progress against what it should be doing at that point.
- **Only the trainworld orchestrator gets** what reads `notes/handoff.md`'s Orchestrator line: the board watch (it stops at once for any other session, so the world orchestrator never runs `watch.py`), the board's orchestrator name, `reserve_cores.ps1`, the hourly watchdog, the code guard and the reminder after a compaction. So the world orchestrator re-reads `notes/handoff-world.md` after compacting and doesn't edit code itself. Its board workers run through `claude_agent.py` or `gemini_agent.py`, whose reports land in the inbox (`reports.py list`); its helpers start through `claude_audit.py`, kept off the board, and report to it directly. The trainworld orchestrator leaves inbox reports on world tasks unread, and hands over (never restarts) a world worker that its watch calls quiet or stalled.
- **Cycling:** `next_orchestrator.py` can't start this role. At about 500k, bring `notes/handoff-world.md` current and ask Anita to start `/takeover trainworld world` in a new Code session in the app, maps folder (or a Windows Terminal tab in the maps root: `claude --model opus "/takeover trainworld world"`).
