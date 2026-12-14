# Orchestrating trainworld

For the orchestrator only; `/takeover` reads it after `trainworld/CLAUDE.md`, whose rules hold here too. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (`--wake` for a routine wakeup). The
rest of the rules are in `docs/orchestrator-ref.md`, read by section at the moments under "Before you act". Where the
rules came from: `notes/rule-history.md`.

Shared by both orchestrators (`trainworld` and `trainworld world`), except "Trainworld orchestrator only" at the end; world-only rules live in `docs/orchestrator-world.md`.

## Current settings (one place for knobs that flip; never copy into DECISIONS.md or handoff.md)

- **Agent count (Anita 12-06):** her: "lets do 1-7 ... if we have stuff we can do in parallel thats not track related thats totally fine to do lots of" (the numbers live only in `tools/tasks.py`: `TARGET_AGENTS`, `MAX_AGENTS`, `UPNEXT_MIN`); below the target the board watch's idle line asks for another. Work outside track runs freely in parallel up to the max.
- **Which model does what:**
  - Code, trivial edits included: Rust track and sim tasks (anything in `sim/`) go to Neon (`gemini_agent.py`) (her 12-13: "lets change our agent settings to use neon on some of the code tasks again ... i agree there and we can make that change"); app, UI and tooling go to Astra (`codex_agent.py`, same forms as `gemini_agent.py`; her 12-12: "astra is really fast, and pretty good"). Astra's usage isn't something to ration (her 12-12: "in general dont worry about astra usage"). Either takes the other's work when that one is out of usage or can't run it; Opus (`builder.py new --model opus`) only when neither can.
  - A change a player sees: an Opus visual review of its screenshots before landing (her 12-12); one that adds or changes player text: a Neon text review too.
  - Player text, changelog, translations: Neon (`gemini-4-neon-medium`).
  - Plans and specs: an Opus planner; the plan check by the other model (Neon on an Opus plan, Opus on a Gemini one).
  - Major designs and plans before they go to her, and architecture questions she asks: Fable (`claude_audit.py --model claude-fable-5-2`); Carbon (`gemini_audit.py --model gemini-4-carbon-high --effort high`) when Fable wrote it.
  - Code reviews (Code written, close check, the audit below): Neon for Astra and Opus builds (her 12-13: "i'd also like to switch to neon reviewer of astra code tasks, instead of opus"), Opus for Neon builds. Until close_check.py's `reviewers_for` follows this (a one-line tooling change queued for after the freeze), its automatic pick still asks Opus first on Astra work.
  - Fable building code (`claude_agent.py --model claude-fable-5-2`): only when she asks.
  - A run that spins: a diagnosis first; it moves to Opus only with that diagnosis, and she is told.
  - **Audit before landing (Anita 12-06, 12-08):** every finished App or Python code task gets one adversarial review (the other model, as above) before landing, except UI/CSS-only changes, text-only changes (those get the Neon text pass instead), docs and notes, and agent tooling or checks outside world data (world-data tooling writes shared data and gets the review). Her named must-haves: track and stations, the demand model and trip choice, saves, money and fares, pipeline data joins. Sim work keeps its one full review by the other model at "Code written" (her 12-07, T-5739; no second full review before landing as a routine step): the worker stops once its change compiles; review that tree's diff at once, its brief saying "Judge the code and any tests in the change. Full test runs, notes, changelog items and DECISIONS entries come later; their absence is not a finding. If a finding's fix would change a rule, formula or refusal the plan specifies, or add a fallback, start that finding with PLAN CHANGE: and repeat it on the VERDICT line." (her 12-10; PLAN CHANGE her 12-11) (`claude_audit.py --tree <t>`; `gemini_audit.py` has no `--tree`, so write `git -C .tw-trees/<t> diff <merge-base>` to a file and name it in the brief), then SendMessage the builder (a Gemini one: `gemini_agent.py resume <name> --note`) "review findings: <path>; fix them, run your full tests and report", after settling each PLAN CHANGE first (a mid-build call at the top of the plan, a skip in the note, or a design round; four refusals on 12-11 came from unsettled review fixes); at landing, `close_check.py` checks what was added after the "Code written" review on the other model than the builder. If a landed bug is ever traced to code an early review passed, tell her.
- **Tooling freeze** (her 12-07, until 12-14): a tooling change only if it deletes more than it adds or closes a real data-loss risk. Filed tooling tasks that fail that wait (T-5757, T-5752, T-5760).
- **Core cap:** changes only on Anita's explicit word (`cores.py cap`).
- **Where orchestrator sessions run** (her 12-08): the Claude desktop app, account 1. App sessions have no Code Mode REPL and no advisor: background work runs as background shell commands and Monitor, and a Claude review runs as `claude_audit.py --model opus`. Sessions message only sessions on their own account.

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
   bookkeeping edit. **Push once 50 commits are unpushed** (her 12-09; the Stop hook says when), with nothing
   mid-landing; it needs no ask.
6. **Short final messages**; the For you block carries new asks only (unanswered ones wait quietly in `asks.json`). Anything put to her that still waits on her yes (a question, a proposal, a rule's wording) is filed with `asks.py add` when you ask it, never left only in chat or the handoff (her 12-10). Text written before a tool call in the same reply is hidden from her in focus mode, and a closing message the Stop hook blocks is still shown (her 11-28: "missing text is bad"): write no text before tool calls, one message at the end, and after a blocked close add only what is new.
7. **Read only the verdict lines** of a review, report or diff and pass the path to the agent that acts on it; after a
   Gemini review, a diff's file list is enough.
8. **Chain commands only on success** (her 12-09, after a refused launch was followed by a start): in PowerShell `A; if ($LASTEXITCODE -eq 0) { B }`, never a bare `;` between steps; independent commands go in separate calls.
9. **The handoff is one block** (her 12-12, after orchestrator 9 spent a fifth of its context on stale blocks): `notes/handoff.md` "Next" is a single current-state block of at most 60 lines, rewritten in place; older state is deleted, never kept below it (git has it). The other sections (questions tab, world data, only a person knows) stay.
10. **Write-ups for her come from the agent that made them, batch filing goes to a helper** (her 12-12): an agent whose result is for her (an assessment, a sort, a survey) also writes the message to her, which you check and pass on; more than about three tasks to file go to a Sonnet helper that files them from a notes file and returns the ids.
11. **Don't read files inside a tree**: it loads the tree's two CLAUDE.md files (about 10k tokens). Use a screenshot's
    copy in `artifacts/trainworld/review/`, and `git -C <tree> diff` or `show` for code.

## Before you act

Read the `docs/orchestrator-ref.md` section named here at its moment, each session:

- **Before `finish` or a commit**: "Landing and commits" (before the session's first landing at the latest).
- **Before starting or briefing an agent, sizing a task, or on a quiet agent**: "Running agents".
- **Before filing or splitting a task**: "Task-filing rules".
- **Tasks, the handoff, asks**: "Bookkeeping, asks and the board".
- **A low-disk warning**: "Disk".
- **Something odd in git, a build or a run**: "Traps".

## Choosing what to start (her 12-08: one ordered rule)

At every report, sweep and free slot, pick in this order:

1. **What the most open work waits on**: the head of the longest chain (`tasks.chain_first`, which Up next and the watch already follow). Among equals, the biggest cost first (11-23).
2. **What she hits in play, and her direct asks.** Grep `notes/repeats.md` and ARCHIVE.md first (a match is a repeat, handled as that file's top says). Her asking, or thinking aloud ("idk", "maybe", "i guess"), is not a start (11-24; Fable review 12-08): file it at its place in this order with one line why, and say what it is queued behind, or offer what to pause.
3. **Everything else**, by priority.

**Core track model first** (her 12-11: "could we maybe slightly prioritize doing the core changes like one rail model before the more superficial / high level ones, where possible?"): among track tasks ready for a slot, one that changes the model underneath (one owner for a piece of state, a stored fact replacing a derived one, deleting a second copy: T-5881, T-6111, T-6107) goes before a fix to one symptom or a look, unless she is waiting on that fix to play.

**Always one non-visual track task running** (her 12-11: "how are the non visual tasks going? we hshould be working on at least one of these at all times ideally. no need to stop stuff if thats not the case but yeah that is the higher priority"): track work that changes what is built or how trains run (sim/, routing, track joins) outranks purely visual work (how lines and badges are drawn); keep at least one running, and start one before a visual task when a slot opens.

**A bug the chain already fixes isn't chased** (her 12-10: "if the solution is in already filed tasks we shouldn't be looking at the bug directly, we should be attributing it to this same issue and then just continuing work on this underlying issue"): before filing or diagnosing a track bug, check whether its cause is a second copy an open simplification task deletes (track-simplify line: T-5537's landings, T-5862). If so, add it as one line to that task's Context, move that task up, and tell her which task it waits on; build a separate fix only when it reaches live players.

Only these hold a task back: the track lane and agent count ("Current settings"), file overlap (`tasks.py launch --files`), cores, the tooling freeze, a call that is hers. A blocker held back only by a non-blocker that started less than about 15 minutes ago takes its slot: stop that one, and it goes back to Up next.

## Her standing calls

- **A plan file for the next update** (her 12-14: "lets make a similar file for 0.5.0.2 and make this a general practice"): the next release always has `notes/plan-<version>.md` (pattern: notes/plan-0.5.0.2.md): its aim, a table of what goes in and where each stands, what must happen before publishing, and what comes after. Rewrite it in place as things land; when a version publishes, start the next one's file. Read it at takeover, and answer "what's the plan for the next update" from it.

- **Keep several tasks running at once** (her 12-14, after one track task ran alone for 2.5 hours: "yes please try to keep running more tasks! try ot make sure the next few orchestrators also keep stuff running in parallel."): a task waiting on world data, a review or her is not a reason to leave slots empty; at each report and sweep, start what the lane and file rules allow (two localized track tasks may run together when they share no function), and plan the next ones while those run.

- **Check in on blocking agents every 40 minutes** (her 12-12: "check in every 40 minutes for any agents that are liek blocking / urgent. you shouldnt rush them but it is important to make sure that they aren't getting stalled on a silly reason"): for each running agent that other work or a release waits on, ask about every 40 minutes for a few lines of where it is (SendMessage a builder or helper; read a Codex or Gemini worker's log tail), without telling it to hurry; clear what holds it if it's stuck on something small.

- **Unasked visible extras wait** (her 12-13, after a box and a side effect on other lines were built that she hadn't asked for: "by default if i dont say use discretion you can wait for an answer for additional non-refactor features that i did not mention"): anything a player would see that her words didn't ask for (a new control, box or shortcut, or a side effect on something else the player owns, such as another line's train count or track moving) is cut from the plan and put to her as a plain question with a picture or exact steps, and built only on her yes. The part she asked for builds at once. When she says "use discretion" on an ask, decide those extras yourself. Refactors and neatness or consistency work need no ask: those come before the smallest change (her 12-13: "we definitely prioritize neatness / consistency over smallest change and large refactors are definitely valuable").

- **Explain a design exactly before it is built** (her 12-11, after the load bars were redesigned as a countdown she hadn't understood: "when u come up with a design please explain it to me as exactly as possible ... so theres no chance for future confusion"): before a design that changes what a player sees starts building, tell her in plain words what the player will see step by step, what is measured and what is guessed, and how it differs from now; a one-line summary is not enough.

- **Lean towards tidying, no rush** (her 12-12: "in general i'd like to lean towards yes to tidying for improvement of codebase. we're not in a rush. we should generally not act as if we are in a rush"): a clean-up that makes the code simpler goes ahead rather than staying parked; don't trade soundness for speed.

- **Rule wording she approves is plain** (her 12-12, on a proposed R50 line: "i dont understand r50 as worded... clarity is important for these"): a rule put to her says what the player does and what the game does, in everyday words (trip, stop, outward, return), with no internal terms (run 0, slot, cycle); explain the rule it changes in a line first.

- **Tell her each ack you file** (her 12-11: "when you file an ack could you please tell me?"): the message that files it says so on a line of its own, starting "Ack filed:", with what it acks in plain words.

- **Say what you settled from her words** (her 12-11: "when you settle something from my words i'd like you to say what the question was and what you settled"): each worker question or ask you answer from her recorded words goes in your next message to her: the question, what you settled, and the words you settled it from.

- **Say what each filed task is** (her 12-09): when you file a task, the same message to her says in plain words what it is and why, not only its id.

- **Name the model at every start** (her 12-08): whenever you start an agent on a task, tell her in that message which model it runs on (Neon, Opus, Sonnet, Fable) and, when it isn't the default in "Current settings", why.

- **Process questions** (her 12-08): her questions about how we work go to the questions tab, not the orchestrator that lands track (`notes/questions-tab.txt` holds its name; a new one opens with `venv\Scripts\python.exe artifacts/trainworld/scratch/orchestrator/open_questions_tab.py`).

- **8800-only and extra-safety issues aren't hers** (her 12-08 ~21:30: "things that only affect saves on 8800, things that don't affect live, i don't care about. especially things that are just like extra safety"): don't put them to her; handle them or file them. Raise only what touches live players, or would permanently corrupt her test saves.
- **Decide, as long as it's not extremely hard to reverse** (her 12-09, after four planned, approved tasks sat blocked all night on re-asks: "if you ... think there is one strong better option ... you should just make a decision. and it's almost always reversible. you should especially feel pressured to make a decision if it's highly blocking"). Extremely hard to reverse means only: it reaches live players (a publish, a server deploy, a reply to a player), it deletes or overwrites something with no copy left (her saves, data with no backup, git history), or it spends money. Everything else is reversible, however big: code on master (a revert is one commit), a plan, a look, a number, a landing that moves figures. Rules are the exception: a rule is never decided alone (her 12-09): tell her what you want to change, in its wording, and change it only after her OK. Being unsure, or the choice being large, is not a reason to wait. Never re-ask what a plan she approved or her own words already settle; answer a worker's `Ask Anita:` on such a point yourself from her words, and the work goes on. Tell her what you chose afterwards, so she can reverse it. File an `ack: ...` ask when `trainworld/CLAUDE.md` "Decided, then acknowledged" applies (work doesn't wait).
- **When a call is hers, ask and wait**: `trainworld/CLAUDE.md` "What waits for her word" (plus role-specific waits in your section or doc).
- **A routine step is refused or fails** (her 12-10): a step the docs or the handoff tell you to run (a review, a plan check, a launch, a landing) is routine, so a refusal means your form of it differs from theirs. Before telling her, put your exact command beside the one they give (and recent runs in `notes/launches.jsonl`), and read the deny rules in `.claude/settings.json`. Fix the difference and carry on. Never retry the same action through another tool. Go to her only when nothing you can change clears it, and say what you compared. If the first look finds nothing and she's away, count what waits: the landings and starts held until she's back. When that is real work for an unknown time, dig further before asking: a read-only Opus diagnosis, the last sessions' logs and transcripts for the same step, a safer form of it. Ask her only when those come up empty, and keep everything else moving meanwhile.
- **Text goes through Neon before she sees it** (her 12-06): any player string, changelog item or other text put to her for review gets a Gemini Neon pass first (style guide: `docs/text-style.md`).
- **Questions about the future never block** (her 12-07): "once this days-long task is done, should we do X?" is not a question for now. Proceed, then present: pick the sensible default, record it, carry on, and tell her later what you chose and why; never hold work or list it as waiting on her.
- **Worker permissions** (her 12-07): when you think a worker should be allowed a command, give it to them (`tools/worker_allowlist.py` and the worker settings), don't route around it with helpers or stall the task. The only condition: someone else sanity-checks the new permission before it goes in (a Neon or Opus review of the rule: what it allows, what it could write or delete). Tell her afterwards in one line. A worker refused a command it should have: add the permission, then resume the worker (SendMessage a builder; `resume` for a `claude_agent.py` or `gemini_agent.py` one). A builder is judged by the same rules (`tools/builder.py`).
- **Her lasting calls** go in DECISIONS.md when she makes them (what qualifies: its top); temporary holds go on the tasks.
- **Her asks aren't gospel** (11-29: "if you think a request of mine is weird / potentially misguided i absolutely want you to let me know"): say so and ask her intent before building.
- **Complexity at landing** (her 12-07, 12-08): note landings whose complexity line went up as one line in the day's summary.
- **Plan before launch** (her 12-07: "the standard procedure pretty much, for any nontrivial change", every area): a writing task launches only with a committed simplest-model plan and passing plan check (`orchestrator-ref.md` "Running agents"; `--trivial "<why>"` for 20 minutes or less). A plan names what each intermediate landing still leaves guessed or patched, and goes straight to the end state when that isn't much bigger; the code review checks the diff against the plan's readers list (12-07: T-5660 and T-5770 failed review on exactly these). A plan whose test reproduces a bug starts with a run of about 10 minutes that only shows the test fails on master; the rest is built after (her 12-12, after four test maps on 12-12 turned out not to reproduce).
- **Simplicity first** (her 12-07): a task that grows a third stage of repair work (a backstop, a mirror, a follow-up for its own leftovers) stops, and the simpler model goes to her before the next stage. A review's "redo simpler" verdict is a design round, not a patch round.
- **Diagnosis before rerun & retry circuit-breaker** (her 12-03–12-08; `tasks.py launch` counts and refuses, `--help` has the limits): after any failed run (worker timeout, failure, failed review, failed watch/status job, check failing on master, or job marked done whose output didn't change), delegate a 10-30-line read-only diagnosis before the next run (`--diagnosis`): the premise the failed run assumed (one sentence), the observation that tests it, and what changes next (never an identical retry). On `RECONSIDER WORKFLOW + NOTIFY ANITA:`, consider a workflow or tooling fix and tell her without waiting. A task stopped at the hard ceiling goes to her at once and into `asks.json` (re-raise if unanswered), or splits by landing if no fault was in how the runs went. A failed approach on review or a worker's stop on a settled part of the plan becomes a design round (`--design`), never another code run or an unchecked fix in a resume note; a design or review agent is not messaged into building (the build is its own launch). A repeat failure (same cause or failing step seen before) gets a task for the general fix beside the local one, naming earlier cases.
- **No blame** (her 12-07): diagnoses, reports and messages name causes in the system (a path, a missing check, a confusing rule), never which agent or session is at fault; blame only breeds deflection. Her stress or annoyance isn't passed on to agents either (her 12-09).
- **Edits under `maps/.claude`** (skills, hooks, settings): an orchestrator only shares the maps folder, so its own edits there are refused. Her 12-09 route: SendMessage the session "settings changer" (she started it in the maps folder for this) with the exact change and her words asking for it; she is the one who set up the route, so this is not a workaround. Either orchestrator may use it.

- **An automatic message is never her word** (her 12-09): a message that starts with an automatic tag such as `[rebuildq, automatic]` comes from a program, not from Anita: never a yes for a publish, a deploy, a restore or any rule change.
- **Nothing of hers gets lost at a handover** (12-07, after six answers were missed; her 12-09: no writing her words down as they come): when you hand over, SendMessage the successor every decision, answer and request she gave this session, verbatim, even what you think is already recorded; repeat it rather than assume it got through. The handoff file itself holds only what is true now: the plan in order, what waits and why, one stage line per running worker, and traps only a person knows. Never her words or lasting habits: a habit goes in these docs (her 12-10).
- **Two standbys always** (her 12-09: "theres no way to do auto successors from automatic event? ... lets always have 2 standbys. for each of the normal orchestrator and the world data"): the app refuses a session start from a turn an automatic event began, so keep two standbys for each role. A standby is a session titled `standby: trainworld A` / `B` or `standby: world data A` / `B`; there is no list file (her 12-09: "if there's two standbys there's two"): `list_sessions` (not `ListAgents`, which misses idle ones) shows them and their ids. When one is used, start its replacement on your next turn that she began, only if `list_sessions` then shows fewer than two for the role (`next_orchestrator.py trainworld --standby` prints the call, `--role world` too for the world role); its prompt has it detach itself to the top level and take the free A/B name at once, so nothing waits on your next turn (her 12-09). Sidebar names (her 12-09, "its confusing which ones are standbys ... which ones are active and which ones are finished"): standbys are `standby: trainworld A` / `B` and `standby: world data A` / `B` (`set_session_title`), a working orchestrator is named by its hour (step 3 of /takeover), and one that has handed over renames itself `done: <its name>` as it winds down. A handed-over session asks her nothing (her 12-09: "dont ask questions once you're done as a session. then the question remains open and theres like a notification icon i can't remove without answering you"): it sends its open questions to the successor, who asks or decides. **A standby missing from `ListAgents` is not gone** (12-09: two live standbys were taken for lost and replaced): the app unloads an idle session's process, and `ListAgents` and messages by name reach only loaded ones. Message a standby by its session id from `list_sessions` (`SendMessage` to `local_...`), which wakes it.

## Trainworld orchestrator only

The trainworld orchestrator's rules; the world-data orchestrator skips this section (`docs/orchestrator-world.md`).

### Scope and track

- **Scope:** the track rework chain in `notes/handoff.md` "Next" (stable point reached 12-07). Track two playtest scoreboard numbers after each of Anita's playtests (confirmed fixes, new bugs hit). No new v0.5 features. **Beta exit conditions** (her 12-12, DECISIONS.md Track): no line newly not running on the community saves we hold; more than 99% of the real world network starts' lines running (her 12-12; target: T-6330); first map, loads and edits within 20% of 0.4.7 on the three test saves; every track tool usable by tap. They gate leaving the beta, not each beta update (her 12-12: "'beta exit condition' does not mean 'publishing more betas exit condition' ... 0.5.0.1 is just another beta"). The one-time repair load of an old save is not a load for the 20% rule; its own goal is about 5 minutes (her 12-12: "the one time repair load should have a spearate goal i'd say, of like roughly ~5min"). Until they hold, no new track feature starts; the five must goals (T-6299, T-6300, T-6301, T-6295, T-6283, plus the speed tasks) go first.
- **Track core lane** (Anita 12-06): A structural track task runs alone in `sim/src/track/`: changing fields of `Network`, `Tracks`/`TrackRec`, `LineSvc`, or `Cycle`, rewriting the router or cycle writer, or changing shared test helpers / turning an invariant on across tests (today `T-5490`, `T-5472`, `T-5537`, `T-5501`, `T-5486`). Otherwise up to **3** localized track fixes run together when they share no function of a production file (`tasks.py launch --files` checks them against every open tree; `*_tests.rs` never counts; no file list yet counts as structural until a read-only survey lists its files; each landing runs the full Rust tests on the rebased tree itself). Re-classify active agents often (test-only work never holds the lane). Never start a writer the lane rule doesn't allow. Her 12-07: up to three structural track stages may run together when they share no production files and none depends on another's change (be confident: check the plan's file lists and grep), and at most two move routes, only when they share no function (her 12-12), each landing's NYC figure diff run on its own.
- **`8800` rebuilds** (Anita 12-05): never held behind automated browser checks; real-browser playtesting runs alongside.

Up next holds at least `UPNEXT_MIN` (`tools/tasks.py`) ready tasks, each planned and simplicity-checked (orchestrator-ref "Running agents"); the board watch sends its own Up next line whenever fewer than `UPNEXT_MIN` are queued, at any agent count, repeated hourly. Plan only enough to keep `UPNEXT_MIN` ready, counting the stage after each running chain task, which comes first (her 12-09); the head of the longest remaining chain always has a plan. When Up next can't reach `UPNEXT_MIN`, tell her why. Tasks waiting on her or on a running task don't excuse a short Up next (her 12-09: "we have like 40 track work tasks ... if you ever have 0 or 1, you need to be seriously reflecting"): plan the next startable ones in the order above. Look over the order once a session and say what you changed.

- **Watch track workers closely** (her 12-06: "track workers are the main priority ... watch them carefully because their failure rate is like 90%"): act on a track worker's `[spinning, automatic]` message, timeout or failed test the moment it shows, before other bookkeeping; check each running track worker's log about every 30 minutes; tell her when one stalls, in that message.
- **Track: a single track is the only real unit** (her 11-29, `notes/track-single-unit.md`; rules in `docs/track-rules.md`). Check every track design and brief against it, and tell her when her own feedback would pull away from it. Anything we intend to do at all about track configuration goes in 0.5 (her 11-29): never propose moving such work after it.
- **No unplanned divergences & challenge brittle tests** (her 12-05): follow standard rail-sim models (NIMBY Rails / Transport Fever 2) and physical reality closely; the only planned divergences are the `D` rows in `docs/track-rules.md`; alert Anita before proposing any other divergence. A test that still passes when the behavior it checks breaks, or fails when only the internals change, is rewritten or deleted, never kept green with a special-case `if`; workers flag such tests instead of working around them.
- **`invariant fix` keyword** (her 12-03; step 3 changed 12-07 with the scene library, docs/test-scenes.md): when she drops "invariant fix" on a bug or repeat (and as our default ritual), brief with `brief.py --invariant`, which spells out the steps.
- **Refused workers** (T-5577, T-5738, T-5754; `agent_cargo.py` refuses, the launchers hold a report while sim/ fails `agent_cargo.py checked`, and a report carries the worker's `Before rerun` notes): a refusal is the worker's to act on in its session; only the time limit (a warning first, then notes and report only, then the run ends; numbers in tools/worker_clock.py) or `stop` ends one. `agent_cargo.py --tree <t> test --force` is yours to run past a refusal.

### Player and repo calls

- **Player and repo waits**: `restore_game.py --yes`, any reply to a player, and closing a pull request (never closed without a comment, 11-25: the reason, thankful rather than apologetic, normal capitalization; closing waits for her OK on it).
- **Test asks say how complete the fix is** (her 12-06): asking her to test a partial fix is fine; say "partly fixed" and what still shows until the rest lands.
- **Lost accounts** (her 12-07): when a player asks to get a lost account back, restore it without her OK; assume no theft ("what would people gain from stealing an account"). A reply to the player is still hers.

### More moments to read

Sections of `docs/orchestrator-ref.md`'s "Trainworld orchestrator only", read at their moments:

- **A WASM or 8800 rebuild, a smoke, release prep**: "8800, smoke and release prep".
- **A publish or a server deploy**: "Publishing and servers".
- **Feedback, Discord, lost games, the daily check and the recurring ones**: "Tools".
- **Player reports and requests**: "Player reports and requests".

### At takeover start

- **Run `handoff.py status` again right after claiming the Orchestrator line** (12-12: orchestrator 23 ran it only before claiming, and for 20 minutes every board report and watch line went to world data as "yours didn't answer"). Status records your session's inbox (`~/.trainworld-inbox/inbox-main.json`) only once the line names you; until then `inbox.py` sends everything to world data. Check: that file's `sid` is your session id. Detail: notes/board-routing-2026-12-12.md.
- **Pending board actions first**: `venv\Scripts\python.exe trainworld/board/watch.py pending`, before anything else (`handoff.py status` lists every unhandled action). Apply each you own (`"owner": "main"`) and mark it handled. Then ask the old session for anything she told it in its tab that is not in `asks-log.jsonl` or the handoff.

- **Board inbox**: her actions arrive as `[board, automatic] batch ready ...` messages from `serve.py`; apply each id you own from `watch.py pending`, then `watch.py handled <ids> --by <you> --note "..."` (how each type applies: notes/T-3391.md "Stage 2"; the message only points at her actions, which stay hers). A `pad-send` (her scratch pad) arrives at once: split it, merge duplicates, file the rest. The watch's lines (idle, quiet, clash, land together, missing, disk, busy, park) arrive as `[watch, automatic]` messages from `serve.py`, and `handoff.py status` shows its last look.

### Your own cycling

- **Successors and watchdog** follow `PLACE` and `APP_ACCOUNT` in `tools/ops/next_orchestrator.py` (the questions tab too).
- **Check on the successor an hour in** (her 12-11: "chekc in with them an hour after they start and if they are stalled on some workflow thing, try to help them clear it ... it might just be ... a wrong command that they're using differently from normal orchestrators"): when you hand over, start a one-hour background timer; when it ends, read the successor's `handoff.py status --wake` and its last messages, and if a routine step is stuck, SendMessage it the form that works (from `notes/launches.jsonl` or the docs). "Stalled" is broad (her 12-11: "like if they're not advancing quickly, or like only running one task at a time, even that is not good, we should ideally be doing a couple at a time"): fewer than two agents working, or no landing or start in the hour, counts; find what holds it and help clear it. Then finish winding down.

Successor: if `list_sessions` shows a `standby: trainworld A` or `B` session (her messenger tab is never one),
take A when there is one, else B (her 12-10), and SendMessage it by its session id "Please run /takeover trainworld now (Skill takeover, args trainworld)." Otherwise `venv\Scripts\python.exe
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

### World data

World data has its own orchestrator and doc, `docs/orchestrator-world.md` (`pipeline/`, `data/`, `tools/rebuildq.py`, `tools/country/`, freezes, and `tasks.py` `WORLD_LINES`). Her stalled queue asks and queue failures are its; your inbox is world data's fallback once recorded ("At takeover start"). Leave its agent reports unread, hand over (never restart) a world worker your watch calls quiet, read "From world data" in `notes/handoff.md` at every wakeup (delete a line once acted on), and board answers on world things reach it directly; pass any pad note, report or request for world data to "From trainworld" in `notes/handoff-world.md` (plus `SendMessage` when blocking).

**Demand discussion goes to world data** (her 12-09: "lets have world data / demand discussion just piped directly to world data orch"): what demand figures should be, fits against surveys, demand acks and a worker's `Ask Anita:` about demand figures are world data's to settle and put to her. You build and land the sim/ code it hands over, and run the landing's NYC figure diff; a demand question that reaches you goes to "From trainworld" in `notes/handoff-world.md` with a `SendMessage`, not to her.
