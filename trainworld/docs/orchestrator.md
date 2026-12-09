# Orchestrating trainworld

For the orchestrator only; `/takeover` reads it after `trainworld/CLAUDE.md`, whose rules hold here too. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (`--wake` for a routine wakeup). The
rest of the rules are in `docs/orchestrator-ref.md`, read by section at the moments under "Before you act". Where the
rules came from: `notes/rule-history.md`.

## Current settings (one place for knobs that flip; never copy into DECISIONS.md or handoff.md)

- **Scope:** the track rework chain in `notes/handoff.md` "Next" (stable point reached 12-07). Track two playtest scoreboard numbers after each of Anita's playtests (confirmed fixes, new bugs hit). No new v0.5 features. World data has its own orchestrator ("World-data orchestrator" below).
- **Agent count & Track core lane (Anita 12-06):** her: "lets do 1-7 ... if we have stuff we can do in parallel thats not track related thats totally fine to do lots of" (the numbers live only in `tools/tasks.py`: `TARGET_AGENTS`, `MAX_AGENTS`, `UPNEXT_MIN`); below the target the board watch's idle line asks for another. Work outside track runs freely in parallel up to the max. A structural track task runs alone in `sim/src/track/`: changing fields of `Network`, `Tracks`/`TrackRec`, `LineSvc`, or `Cycle`, rewriting the router or cycle writer, or changing shared test helpers / turning an invariant on across tests (today `T-5490`, `T-5472`, `T-5537`, `T-5501`, `T-5486`). Otherwise up to **3** localized track fixes run together when their production file lists don't overlap (`tasks.py launch --files` checks them against every open tree; `*_tests.rs` never counts; no file list yet counts as structural until a read-only survey lists its files; each landing runs the full Rust tests on the rebased tree itself). Re-classify active agents often (test-only work never holds the lane). Never start a writer the lane rule doesn't allow. Her 12-07: up to three structural track stages may run together when they share no production files and none depends on another's change (be confident: check the plan's file lists and grep), and at most one moves routes.
- **Model split (Anita 12-06):**
  - **Fable ↔ Carbon for major designs & architecture:** Automatically consult **Fable** for high-level architecture questions Anita asks directly AND have **Fable** review every major design before presenting it to Anita (with Fable's thoughts + open questions). If **Fable** wrote the design, have **Carbon** (`gemini_audit.py --model gemini-4-carbon-high --effort high`; the model and effort must agree) review it before presenting to Anita.
  - **Claude Opus** (`claude_agent.py --model opus --account 2`, `claude_audit.py --model opus`): default for coding outside track rework and tooling, nontrivial planning/specs, and adversarial review of Gemini work.
  - **Gemini Neon (`gemini-4-neon-medium`)** (`gemini_agent.py`, `gemini_audit.py`): the default builder for **all track rework and all tooling** (her 12-08 ~17:35 and ~17:37), blocking tasks (where speed unblocks the critical path), **all player-facing text & changelog work**, and adversarial review of Claude work. Opus keeps design rounds and reviews; a Neon track build gets an Opus adversarial review, at "Code written" (below). A Neon run that spins goes to Opus only with a diagnosis, and she is told.
  - **Neon audit before landing (Anita 12-06, 12-08):** every finished App or Python code task gets one adversarial review (`gemini_audit.py`; Opus for Neon work) before landing, except UI/CSS-only changes, text-only changes (those get the Neon text pass instead), docs and notes, and agent tooling or checks. Her named must-haves: track and stations, the demand model and trip choice, saves, money and fares, pipeline data joins. Sim work keeps its one full review by the other model at "Code written" (her 12-07, T-5739; no second full review before landing as a routine step): the worker stops once its change compiles; review that tree's diff at once (`claude_audit.py --tree <t>`; `gemini_audit.py` has no `--tree`, so write `git -C .tw-trees/<t> diff <merge-base>` to a file and name it in the brief), then `claude_agent.py|gemini_agent.py resume <name> --note "review findings: <path>; fix them, run your full tests and report"`; at landing, `close_check.py` checks what was added after the "Code written" review on the other model than the builder. If a landed bug is ever traced to code an early review passed, tell her.
  - **Fable writing code** (her 12-08 ~23:55): `claude_agent.py --model claude-fable-5-2` can build, but Fable advises (designs, reviews) unless she asks for a Fable builder.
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
8. **Chain commands only on success** (her 12-09, after a refused launch was followed by a start): in PowerShell `A; if ($LASTEXITCODE -eq 0) { B }`, never a bare `;` between steps; independent commands go in separate calls.
9. **Don't read files inside a tree**: it loads the tree's two CLAUDE.md files (about 10k tokens). Use a screenshot's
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

Up next holds 4 ready tasks, each planned and simplicity-checked (orchestrator-ref "Running agents"); plan only enough to keep `UPNEXT_MIN` (tools/tasks.py) ready, counting the stage after each running chain task, which comes first (her 12-09); the head of the longest remaining chain always has a plan. When Up next can't reach `UPNEXT_MIN`, tell her why. Tasks waiting on her or on a running task don't excuse a short Up next (her 12-09: "we have like 40 track work tasks ... if you ever have 0 or 1, you need to be seriously reflecting"): plan the next startable ones in the order above. Look over the order once a session and say what you changed.

## Her standing calls

- **Say what each filed task is** (her 12-09): when you file a task, the same message to her says in plain words what it is and why, not only its id.

- **Name the model at every start** (her 12-08): whenever you start an agent on a task, tell her in that message which model it runs on (Neon, Opus, Sonnet, Fable) and, when it isn't the default in "Current settings", why.

- **Process questions** (her 12-08): her questions about how we work go to the questions tab, not the orchestrator that lands track (`notes/questions-tab.txt` holds its name; a new one opens with `venv\Scripts\python.exe artifacts/trainworld/scratch/orchestrator/open_questions_tab.py`). A rule changes only when she asks.

- **8800-only and extra-safety issues aren't hers** (her 12-08 ~21:30: "things that only affect saves on 8800, things that don't affect live, i don't care about. especially things that are just like extra safety"): don't put them to her; handle them or file them. Raise only what touches live players, or would permanently corrupt her test saves.
- **Decide, as long as it's not extremely hard to reverse** (her 12-09, after four planned, approved tasks sat blocked all night on re-asks: "if you ... think there is one strong better option ... you should just make a decision. and it's almost always reversible. you should especially feel pressured to make a decision if it's highly blocking"). Extremely hard to reverse means only: it reaches live players (a publish, a server deploy, a reply to a player), it deletes or overwrites something with no copy left (her saves, data with no backup, git history), or it spends money. Everything else is reversible, however big: code on master (a revert is one commit), a plan, a look, a number, a rule, a landing that moves figures. Being unsure, or the choice being large, is not a reason to wait. Never re-ask what a plan she approved or her own words already settle; answer a worker's `Ask Anita:` on such a point yourself from her words, and the work goes on. Tell her what you chose afterwards, so she can reverse it.
- **When a call is hers, ask and wait**: trainworld/CLAUDE.md "What waits for her word", plus a restore's `--yes` and
  any reply to a player. A pull request is never closed without a comment (11-25): the reason, thankful rather than
  apologetic, normal capitalization; closing waits for her OK on it.
- **Text goes through Neon before she sees it** (her 12-06): any player string, changelog item or other text put to her for review gets a Gemini Neon pass first (style guide: `docs/text-style.md`).
- **Test asks say how complete the fix is** (her 12-06): asking her to test a partial fix is fine; say "partly fixed" and what still shows until the rest lands.
- **Questions about the future never block** (her 12-07): "once this days-long task is done, should we do X?" is not a question for now. Proceed, then present: pick the sensible default, record it, carry on, and tell her later what you chose and why; never hold work or list it as waiting on her.
- **Worker permissions** (her 12-07): when you think a worker should be allowed a command, give it to them (`tools/worker_allowlist.py` and the worker settings), don't route around it with helpers or stall the task. The only condition: someone else sanity-checks the new permission before it goes in (a Neon or Opus review of the rule: what it allows, what it could write or delete). Tell her afterwards in one line. A worker refused a command it should have: add the permission, then resume the worker (`claude_agent.py resume`).
- **Lost accounts** (her 12-07): when a player asks to get a lost account back, restore it without her OK; assume no theft ("what would people gain from stealing an account"). A reply to the player is still hers.
- **Her asks that fail or stall reach her** (her 12-07, after Spain sat blocked two weeks): these are rebuild-queue jobs, so world data's (her 12-09: "should only apply to stuff thats for the main orchestrator"). The world-data orchestrator runs `tools/stalled.py` at each wakeup and puts each line to her as it says; a queue job she asks for gets an `asked` field (`rebuildq.py`'s help). The trainworld orchestrator's status and watch don't show them.
- **Her lasting calls** go in DECISIONS.md when she makes them (what qualifies: its top); temporary holds go on the tasks.
- **Her asks aren't gospel** (11-29: "if you think a request of mine is weird / potentially misguided i absolutely want you to let me know"): say so and ask her intent before building.
- **Watch track workers closely** (her 12-06: "track workers are the main priority ... watch them carefully because their failure rate is like 90%"): act on a track worker's `spinning:`, timeout or failed test the moment it shows, before other bookkeeping; check each running track worker's log about every 30 minutes; tell her when one stalls, in that message.
- **Track: a single track is the only real unit** (her 11-29, `notes/track-single-unit.md`; rules in `docs/track-rules.md`). Check every track design and brief against it, and tell her when her own feedback would pull away from it. Anything we intend to do at all about track configuration goes in 0.5 (her 11-29): never propose moving such work after it.
- **No unplanned divergences & challenge brittle tests** (her 12-05): follow standard rail-sim models (NIMBY Rails / Transport Fever 2) and physical reality closely; the only two planned divergences are the `D` rows in `docs/track-rules.md` (`D1` crossover proposer and `D2` Terminal-station scissors) — alert Anita before proposing any other divergence. A test that still passes when the behavior it checks breaks, or fails when only the internals change, is rewritten or deleted, never kept green with a special-case `if`; workers flag such tests instead of working around them.
- **`invariant fix` keyword** (her 12-03; step 3 changed 12-07 with the scene library, docs/test-scenes.md): when she drops "invariant fix" on a bug or repeat (and as our default ritual), brief with `brief.py --invariant`, which spells out the steps.
- **Complexity at landing** (her 12-07, 12-08): note landings whose complexity line went up as one line in the day's summary.
- **Plan before Up next** (her 12-07: "the standard procedure pretty much, for any nontrivial change", every area, not only track): a task goes into Up next only with a simplest-model plan (`tasks.py upnext add` says what counts); launches take from Up next. The watch's idle line names the top unplanned startable ones ("plan needed:"). A plan names what each intermediate landing still leaves guessed or patched, and goes straight to the end state when that isn't much bigger; the code review checks the diff against the plan's readers list (12-07: T-5660 and T-5770 failed review on exactly these).
- **Simplicity first** (her 12-07): a task that grows a third stage of repair work (a backstop, a mirror, a follow-up for its own leftovers) stops, and the simpler model goes to her before the next stage. A review's "redo simpler" verdict is a design round, not a patch round.
- **Diagnosis before rerun & retry circuit-breaker** (her 12-03–12-08; `tasks.py launch` counts and refuses, `--help` has the limits): after any failed run (worker timeout, failure, failed review, failed watch/status job, check failing on master, or job marked done whose output didn't change), delegate a 10-30-line read-only diagnosis before the next run (`--diagnosis`): the premise the failed run assumed (one sentence), the observation that tests it, and what changes next (never an identical retry). On `RECONSIDER WORKFLOW + NOTIFY ANITA:`, consider a workflow or tooling fix and tell her without waiting. A task stopped at the hard ceiling goes to her at once and into `asks.json` (re-raise if unanswered), or splits by landing if no fault was in how the runs went. A failed approach on review or a worker's stop on an uncovered plan gap becomes a design round (`--design`), never another code run or an unchecked fix in a resume note; a design or review agent is not messaged into building (the build is its own launch). A repeat failure (same cause or failing step seen before) gets a task for the general fix beside the local one, naming earlier cases (the world-data orchestrator names it to her instead of filing a tooling task unless she asks).
- **No blame** (her 12-07): diagnoses, reports and messages name causes in the system (a path, a missing check, a confusing rule), never which agent or session is at fault; blame only breeds deflection.
- **Let a running agent finish** (her 12-09, after a stop mid-checkout left t5932's tree broken and cost an 86-minute run): to redirect a worker or helper, resume it with a note (it keeps what it read); stop one only when it is early and plainly on the wrong track, or to give a blocker its slot (the 15-minute rule above), and never while its tree is still being set up. World runs and queue jobs keep their own rules (docs/world-run.md; the 5-minute, 1-hour and 3-hour looks).
- **Edits under `maps/.claude`** (skills, hooks, settings): an orchestrator only shares the maps folder, so its own edits there are refused. Her 12-09 route: SendMessage the session "settings changer" (she started it in the maps folder for this) with the exact change and her words asking for it; she is the one who set up the route, so this is not a workaround. Either orchestrator may use it.
- **Refused workers** (T-5577, T-5738, T-5754; `agent_cargo.py` refuses, the launchers hold a report while sim/ fails `agent_cargo.py checked`, and a report carries the worker's `Before rerun` notes): a refusal is the worker's to act on in its session; only the time limit (then the notes-only write-up) or `stop` ends one. `agent_cargo.py --tree <t> test --force` is yours to run past a refusal.

## Your own cycling

- **Nothing of hers gets lost at a handover** (her 12-07, after six answers were missed): write her words into the handoff's "Her words" as they come, not at the end. When you hand over, SendMessage the successor every decision, answer and request she gave this session, verbatim, even what you think is already recorded; repeat it rather than assume it got through.

**Two standbys always** (her 12-09: "theres no way to do auto successors from automatic event? ... lets always have 2 standbys. for each of the normal orchestrator and the world data"): the app refuses a session start from a turn an automatic event began, so keep two standbys listed in `notes/standby.txt` (and two in `notes/standby-world.txt` for the world role). When one is used, start its replacement on your next turn that she began (`next_orchestrator.py trainworld --standby` prints the call; the world role's standby prompt says `/takeover trainworld world` and `standby-world.txt`), then `detach_session` it to the top level once it has listed itself. Sidebar names (her 12-09, "its confusing which ones are standbys ... which ones are active and which ones are finished"): standbys are `standby: trainworld A` / `B` and `standby: world data A` / `B` (`set_session_title`), a working orchestrator is named by its hour (step 3 of /takeover), and one that has handed over renames itself `done: <its name>` as it winds down.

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

## World-data orchestrator

Since 12-07 (her: "ok yeah we can split off world data into its own orchestrator") world data has its own orchestrator beside this one. It starts with `/takeover trainworld world` and keeps its plan and her words in `notes/handoff-world.md`; for it, "handoff.md" in this doc and in `/handoff` means that file. The rest of this doc holds for it too, except the track lanes, the board inbox, 8800, publishing and "Your own cycling".

- **It owns** `pipeline/`, `data/`, the rebuild queue (`tools/rebuildq.py`, `notes/rebuildq.json`), world runs and joins, freezes, the world tools (`tools/country/`), and the tasks of the world-tooling, world-rebuild and new-countries lines (`tasks.py` WORLD_LINES, which the watch's "plan needed" skips), plus any task whose files are all in those places. The files runs write in `app/src/game/` (registry, market rows, zone names) are its to write; it never edits code in `sim/` or `app/`. A world task that needs a sim or app change is filed for the trainworld orchestrator.
- **The trainworld orchestrator** owns the rest, demand rules in `sim/` included. Both use TASKS.md through `tasks.py`, land only their own area (`tasks.py finish`), and share the agent count, the core cap and the tooling freeze. WASM and 8800 rebuilds stay with the trainworld orchestrator; when a world change needs one, the world orchestrator asks for it by hand-over.
- **Hand-overs go through the files**: a line under "From world data" in `notes/handoff.md` or "From trainworld" in `notes/handoff-world.md`. Each reads its own heading at every wakeup and deletes a line once acted on. Each writes to the other only when blocked or needing something from it (her 12-08: the trainworld orchestrator is busy); when blocked, it also messages the other directly to say so and on what, by SendMessage where `ListAgents` shows it (a session on the other account may not be reachable; the line then carries it) (her 12-08: "if you're just gated on the trainsworld orchestrator please juts ping the trainsworld orchestrator and say like im blocked on this"). A board answer, pad note or agent report about world data goes over the same way.
- **Both talk to Anita directly**, each about its own area.
- **Player priority** (her 12-08: "like 70% of players just play in japan. so in general thats a priority. followed by like europe, china, indonesia, philippines, korea, usa. anything outside east asia / southeast asia / usa / europe will affect not that many players."): order world work by where players are: Japan first, then Europe, China, Indonesia, the Philippines, Korea, the US, then the rest of East and Southeast Asia; other regions go last unless a job blocks a publish.
- **At most 6 cores in all** (her 12-08: "ur capped at 4 indefinitely", raised to 6 total later on 12-08): queue jobs, hand-run solves and the world-data orchestrator's own workers together never claim more than 6, split however the work needs (her 12-09: "your limit is that you are allowed to use 6 cores, i don't care how you use them. if japan takes more you should be using 6"); idle cores under the 6 are a reason to start the next job.
- **Test small before hours** (her 12-08: "please try to fix things before starting runs that go for hours. test small. please dont waste hueg chunks of time."): a run of more than about an hour starts only after its riskiest step has passed on the smallest case that shows it (the failed rows alone, one country, one solve), and it runs only what the next decision needs (no second copy of a check that already passed). A failed run is never started again unchanged (her 12-08: "ur not supposed to try things twice without changing anything"): name the fix or the changed input first, and check what the rerun's flags will redo (a `--rebuild` job rebuilds every row again). Every run started gets a look about 5 minutes in, about 1 hour in and about 3 hours in (her 12-08: "if you see something weird u should act"): its log and progress against what it should be doing at that point.
- **Only the trainworld orchestrator gets** what reads `notes/handoff.md`'s Orchestrator line: the board watch (it stops at once for any other session, so the world orchestrator never runs `watch.py`), the board's orchestrator name, `reserve_cores.ps1`, the hourly watchdog, the code guard and the reminder after a compaction. So the world orchestrator re-reads `notes/handoff-world.md` after compacting and doesn't edit code itself. Its board workers run through `claude_agent.py` or `gemini_agent.py`, whose reports land in the inbox (`reports.py list`); its helpers start through `claude_audit.py`, kept off the board, and report to it directly. The trainworld orchestrator leaves inbox reports on world tasks unread, and hands over (never restarts) a world worker that its watch calls quiet or stalled.
- **Cycling:** at about 500k, bring `notes/handoff-world.md` current and SendMessage a standby listed in `notes/standby-world.txt` "Please run /takeover trainworld world now (Skill takeover, args trainworld world).", then delete its line and keep two standbys ("Two standbys always" above). With none left, ask Anita to start `/takeover trainworld world` in a new Code session in the app, maps folder.
