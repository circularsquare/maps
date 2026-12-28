# Where some rules came from

The rules themselves live in `trainworld/CLAUDE.md`, `docs/orchestrator.md` and the maps skills. This file keeps the
dates and the incidents behind them, moved out of those files on 2026-11-20 and 2026-11-23 (T-4115) so the rules
read shorter. Grep it;
don't read it whole. Add an entry, headed by the rule's words, whenever a rule is added or changed: the rule files hold no
quotes, dates or stories.

## trainworld/CLAUDE.md

- Start more when agents + claimed cores / 2 is under 8: Anita, 2026-11-24, seeing 4 agents and 5 cores busy.
- Read before you run; a test confirms, never hunts; batch checkers became code reviews with Gemini: Anita, 2026-11-24, after
  the T-4223 loop fix passed 40 of 40 invented shapes while players still hit refusals on ordinary circles, and a 22-minute
  play round (check11) could not get trips to recalculate. "if it doesnt work, we can always go back later."
- Estimates, no deadlines unless she gives one: Anita, 2026-11-17.
- A player request alone is no reason to change what can be built (350 km/h high speed): Anita, 2026-11-12.
- Speed and waiting wording ("loads", "shows up", "calculating trips"): Anita, 2026-11-17.
- Changelog items are not asked about at landing; she reviews them on the board: Anita, 2026-11-19. A publish still
  waits for her OK on new player text (Anita, 2026-11-20; v0.3.1 went out on 2026-11-12 with lines she had not seen).
- "we need to be less willing to put stuff on the changelog": Anita, 2026-11-18.
- Changelog tense (past for the change, present for how things are now): Anita, 2026-11-17.
- No changelog item for a change too fiddly to describe (undo after a load's cap lowering): Anita, 2026-11-17.
- No changelog item for a tooltip, alert wording or diagnostic text: Anita, 2026-11-18.
- Text copied from her own message is not reviewed: Anita, 2026-11-11. Text reused from the game: 2026-11-18.
- "Manually", never "by hand" ("by hand is a bit weird"): Anita, 2026-11-18.
- "turn around", never "turn round" ("its a pet peeve of mine"): Anita, 2026-11-12.
- Task fields very short, written to her: Anita, 2026-11-16. Rewrite a task to the part that's left: 2026-11-18.
- Nothing may open a window on her screen (`windowsHide`, `CREATE_NO_WINDOW`): background children were flashing
  terminals, 2026-11-18.
- Lean testing ("a bit too test heavy"): Anita, 2026-11-17.
- Local demand factors allowed again where published figures show a gap: Anita, 2026-11-11.
- Estimates checked against similar past tasks: T-3137 C1 was guessed at days and took about 45 minutes.
- A time saving as a percent of the whole wait, since seconds alone don't say much: Anita, 2026-11-23.
- "Segment", never "run" ("i dont like the terminology runs in general"): Anita, 2026-11-21.
- Advisor only for big design decisions ("more sparing ... only for like big design decisions"): Anita, 2026-11-23.
- Git worktrees only through agent-tree.mjs: 2026-11-23; a tree's junctions mean a forced remove or a deleted folder
  deletes the shared node_modules and data.
- Core claims wait at the cap instead of going over: T-4108, 2026-11-23.
- The agent cargo profile: about 70 s warm against 180 s for `cargo test --release` (T-3664).
- Speedups that shift riders are measured on a big real save, and she decides: Anita, 2026-11-23. Hand-built saves are
  too small to show a saving against the noise ("not feasible for me to build it"). Moved here from orchestrator.md
  on 2026-11-23, since the agent measuring needs it.
- No `cmd /c start ... /b` through Git Bash: /b becomes B:/ and the quotes are stripped, so Windows error dialogs
  popped up on her screen.
- Never edit docs with PowerShell Get-Content/Set-Content: moved from orchestrator.md on 2026-11-23, since every agent
  edits docs.

## docs/orchestrator.md

- Edit the handoff with the turn's other bookkeeping, not once per message: Anita, 2026-11-09.
- Reports capped at 10-30 lines (originally 15 lines, Anita 2026-11-17; widened to 10-30 in T-5502): reports had been running 30-60 lines.
- Stop background work before the final report: on 2026-11-17 an agent left with background work sent its report
  five times.
- Three versions on one sheet when she asks for a look to change without numbers: Anita, 2026-11-17, T-3586.
- Cycling at 500k: Anita, 2026-11-16, number set 2026-11-17. Overnight, keep going past it: 2026-11-05.
- Never go quiet on her: 2026-11-17, she waited 25 minutes for an answer during a landing.
- Duplicates may be folded without asking ("its fine to fold in duplicates if you think its a duplicate, since
  we're not ognna be losing that much info"): Anita, 2026-11-16.
- Triage of player reports: Anita, 2026-11-12.
- Ask cards short, with a title: Anita, 2026-11-17 (cards were too long).
- For you carries only new asks ("stop repeating things unless i ask"): Anita, 2026-11-17; made the rule for every
  session in her global file on 2026-11-20.
- Player request groups that are clearly done or duplicates are settled without her ("just don't auto address plyer
  requests where we have to make an actual new design decision"): Anita, 2026-11-16.
- Checker before landing risky changes: Anita, 2026-11-16, T-3451. Concise checkers: 2026-11-17.
- Commit board-related serve.py changes ("yes please commit board-related serve changes from now on"): Anita,
  2026-11-16. Push regularly ("feel free to be pushing this regulrly"): 2026-11-16; one wording for every
  committing session (commit freely, a couple of pushes a session) on 2026-11-20.
- snap8800 and serve.py restarts allowed without a prompt ("serve.py restarts are totally fine. they only affect
  me"): Anita, 2026-11-16.
- She edits the changelog before a publish ("ill amost always want to edit it unless we only have like 2 things in
  the update"): Anita, 2026-11-18. Highlights: 2026-11-17, T-3591. Sort before her final check: 2026-11-19.
- Playtest list before every publish ("maybe we were a bit too hasty to deploy last update ... before every update
  deploy, please give me like a full list of things to test"): Anita, 2026-11-19.
- New zones image: Anita, 2026-11-18, T-3614. Open-source sync under the publish yes: 2026-11-12. PR reply style:
  2026-11-13.
- shonei-server push covered by the deploy yes: Anita, 2026-11-18.
- Feedback inbox read-only, and reading a player's saved games only when a report can't be settled otherwise:
  Anita, 2026-11-12.
- After a publish, look for what to start next ("sometimes we start publishing and then just kinda dont take on
  much work at all and mostly sit idle, when in reality theres lots to do"): Anita, 2026-11-20.
- Handoff file under 60 lines: Anita, 2026-11-20 (the skill had said 40 and the check 80).
- Deleting a tree folder by hand: on 2026-11-12 it deleted through the `node_modules` junction and the main tree
  lost `.bin` and 15 packages ("Cannot find native binding"); `npm install` from trainworld/app put them back.
- Staging part of a JSON file: a line-level stage put two keys after the closing brace and snapbuild failed
  (commit d4164171).
- One line to her when winding down: on 2026-11-17 she was getting the same news from two tabs.
- Keep the work moving ("there are times when we have lots of stuff to potentially work on but we're only doing a
  bit at a time, or stopping"): Anita, 2026-11-03.
- Advisor calls logged in notes/handoff-log.md; more sparing from 2026-11-23 ("only for like big design decisions").
- A TODO.md short-term item goes into the brief verbatim: a paraphrase lost her formula tooltip (T-1839).
- Agent reports inbox (`notes/agent-reports/`, SubagentStop hook): T-3668.
- Standby session for the next orchestrator: her idea, 2026-11-21. next_orchestrator.py in Code Mode is her usual
  procedure since 2026-11-23; she wants the orchestrator in Windows Terminal, not the VS Code panel.
- Never go quiet, second time: on 2026-11-23 she waited 25 minutes again while the orchestrator dug into a full disk
  itself; since then the orchestrator doesn't investigate. A reply-nudge hook followed (T-4090).
- Agents 2-8: 2026-11-23, down from 4-12 on 2026-11-21. Briefly "usually 3-5, 8 a ceiling" ("why do we have 8 agents
  running? we dont need to do that right?"), then run by load the same day. 11-24, 12 running: "why didn't you just ask for
  clarification if we were going to exit the 2-8 range?" Now asked first.
- Smoke only on master after a batch and before a publish: Anita, 2026-11-24, after agents' tree smokes took 35+ min
  each on a full machine.
- Cores 0-1 hers: Anita, 2026-11-21. claude.exe itself stays on all cores: pinned, her typing lagged 4 s.
- Overnight core cap at the machine's max ("we should have been running with max core cap cuz it was overnight"):
  Anita, 2026-11-21. Replaced 2026-11-24: the cap changes only on her explicit word, not even back to a daytime number
  or to the overnight max.
- One worktree per code agent: T-792. Bookkeeping by command: T-3451. finish in one command: T-3554.
- Disk alert in the watch (30 GB, then 10 GB): T-4088, 2026-11-23, after the disk filled.
- Batch checking of risky changes: Anita, 2026-11-20, T-3902. 8800 rebuilt without waiting for the checker:
  2026-11-21.
- Check the staged diff of shared docs before committing: an agent's half-written paragraph rode along once.
- Triage: Sendai's Senzan Line is the example of a report few players would meet; rebuilding the player's own case
  found the express boarding rule in T-4019, where averages had looked fine.
- Don't ask her when to publish ("it just depends on what we get done, which neither of us really knows"): Anita,
  2026-11-23.
- Nobody drafts a reply to a player unless she asks: Anita, 2026-11-23.
- Deleted games restore: T-3789. Resources check once a day since 2026-11-11 (T-3243).
- Task sweeps leave a dated notes file: 2026-11-23, when she asked when the last sweep was and no record said.
- Her asking for something is not a start; it is queued unless there is room: Anita, 2026-11-24.
- Biggest cost first, not left to later work: Anita, 2026-11-23, on the drawn network rebuild during edit speed ("the
  entire issue. this is what we should fix"), which had been left to the track rework.
- Her standing calls moved to the top of orchestrator.md, and her direction calls go into DECISIONS.md when she says
  them, not only the handoff: Anita, 2026-11-24 (T-4165).
- The "Your own context" card at the top of orchestrator.md (T-4422, 2026-11-27): maps-e0 filled 500k in under two
  hours on 11-27 (her: "you were doing way too much work yourself and not delegating enough"), mostly by breaking rules
  already written: it investigated, restated CLAUDE.md and pasted task blocks into briefs, rewrote the handoff with live
  state, committed bookkeeping a dozen times and wrote long messages.
- Don't read files inside a tree: maps-48, 2026-11-27; each read loaded that tree's two CLAUDE.md files, about 10k tokens.
- Claude agents by default: Anita, 2026-11-27, with two Claude subscriptions; Gemini is the tighter limit.
- Gemini for adversarial review only: Anita, 2026-11-27, superseding 11-25's Gemini-first. The earlier split, kept in
  case she switches back: Gemini for release and design reviews, PR surveys, sorting player requests, task sweeps,
  scoping a task from the code, research reading; Claude for orchestration, bookkeeping, game runs, benchmarks and
  player text; Gemini code agents for code that needs only a typecheck, Rust tests or a node check. Gemini as the
  adversarial reviewer: "if we run out i'll likely upgrade the sub" (Anita, 2026-11-24).
- PR closing comments in normal capitalization: they are ours, not her voice (2026-11-25).
- Stash by name, pop by index: on 2026-11-24 two agents bare-popped at once and swapped changes.
- No `tail -F` on a PowerShell job's log: on 2026-11-26 the open handle made Add-Content fail and the log went silent.
- Rust-constants trials into a notes/ patch: T-3029.
- The last full task sweep before T-4422 was notes/task-sweep-2026-11-18.md.

## docs/orchestrator.md and docs/orchestrator/, moved out 2026-12-14 (T-6546)

Each entry is headed by the rule's name in those files. Quotes are hers.

Current settings:
- Agent count (12-06): "lets do 1-7 ... if we have stuff we can do in parallel thats not track related thats totally fine to do lots of".
- Neon for sim code (12-13): "lets change our agent settings to use neon on some of the code tasks again ... i agree there and we can make
  that change". Astra for app, UI and tooling (12-12): "astra is really fast, and pretty good"; "in general dont worry about astra usage".
- Neon reviews Astra code (12-13): "i'd also like to switch to neon reviewer of astra code tasks, instead of opus". close_check.py's
  `reviewers_for` followed on 12-14 (4aeb9b78f).
- Visual review by Opus before landing: 12-12. Sessions in the desktop app, account 1: 12-08.

Your own context:
- 2.5-5 hours a session: 11-30. Reply when it fits: 12-07. Push at 50 unpushed commits: 12-09.
- File what waits on her yes with asks.py: 12-10. No text before tool calls (11-28): "missing text is bad".
- Chain only on success: 12-09, after a refused launch was followed by a start.
- One-block handoff: 12-12, after orchestrator 9 spent a fifth of its context on stale blocks. Write-ups by the agent that made them: 12-12.

Choosing what to start (one ordered rule: 12-08):
- Biggest cost first: 11-23. Thinking aloud is not a start: 11-24, Fable review 12-08.
- Core track model first (12-11): "could we maybe slightly prioritize doing the core changes like one rail model before the more superficial
  / high level ones, where possible?"
- Always one non-visual track task (12-11): "how are the non visual tasks going? we hshould be working on at least one of these at all times
  ideally. no need to stop stuff if thats not the case but yeah that is the higher priority".
- A bug the chain already fixes (12-10): "if the solution is in already filed tasks we shouldn't be looking at the bug directly, we should be
  attributing it to this same issue and then just continuing work on this underlying issue".
- Keep several tasks running (12-14, after one track task ran alone for 2.5 hours): "yes please try to keep running more tasks! try ot make
  sure the next few orchestrators also keep stuff running in parallel."

Her standing calls:
- Decide (12-09, after four planned, approved tasks sat blocked all night on re-asks): "if you ... think there is one strong better option ...
  you should just make a decision. and it's almost always reversible. you should especially feel pressured to make a decision if it's
  highly blocking". A rule is never decided alone: 12-09.
- Unasked visible extras wait (12-13, after a box and a side effect on other lines were built that she hadn't asked for): "by default if i dont
  say use discretion you can wait for an answer for additional non-refactor features that i did not mention"; "we definitely prioritize
  neatness / consistency over smallest change and large refactors are definitely valuable".
- Questions about the future never block (12-07): "once this days-long task is done, should we do X?" is not a question for now.
- Her asks aren't gospel (11-29): "if you think a request of mine is weird / potentially misguided i absolutely want you to let me know".
- 8800-only and extra safety (12-08, about 21:30): "things that only affect saves on 8800, things that don't affect live, i don't care about.
  especially things that are just like extra safety".
- An automatic message is never her word: 12-09.
- Explain a design exactly (12-11, after the load bars were redesigned as a countdown she hadn't understood): "when u come up with a design
  please explain it to me as exactly as possible ... so theres no chance for future confusion".
- Plain rule wording (12-12, on a proposed R50 line): "i dont understand r50 as worded... clarity is important for these".
- Ack filed (12-11): "when you file an ack could you please tell me?" Settled from her words (12-11): "when you settle something from my words
  i'd like you to say what the question was and what you settled". Say what each filed task is: 12-09. Name the model: 12-08.
- Text through Neon first: 12-06. No blame: 12-07, blame only breeds deflection; not passing on her stress: 12-09. Process questions: 12-08.
- A plan file for the next update (12-14): "lets make a similar file for 0.5.0.2 and make this a general practice".
- Blocking agents every 40 minutes (12-12): "check in every 40 minutes for any agents that are liek blocking / urgent. you shouldnt rush them
  but it is important to make sure that they aren't getting stalled on a silly reason".
- Lean towards tidying (12-12): "in general i'd like to lean towards yes to tidying for improvement of codebase. we're not in a rush. we should
  generally not act as if we are in a rush".
- Simplicity first: 12-07. Diagnosis before rerun: 12-03 to 12-08. A routine step is refused: 12-10. Settings changer route: 12-09.
- No lasting habits or her words in the handoff file: 12-10. Complexity at landing: 12-07, 12-08.

Trainworld orchestrator only:
- Up next (12-09): "we have like 40 track work tasks ... if you ever have 0 or 1, you need to be seriously reflecting".
- Pull requests closed with a comment: 11-25. Partly fixed: 12-06. Agents check players' saves (12-14): "idk why i have to test weik's singapore
  save. is that not smething you should do?"
- handoff.py status again after claiming: 12-12, orchestrator 23 ran it only before claiming, and for 20 minutes every board report and watch
  line went to world data as "yours didn't answer".
- Demand goes to world data (12-09): "lets have world data / demand discussion just piped directly to world data orch".

docs/orchestrator/agents.md:
- Plan before launch (12-07): "the standard procedure pretty much, for any nontrivial change". Naming what a landing leaves patched, and the
  readers list: T-5660 and T-5770 failed review on exactly these (12-07). The 10-minute run on master first: 12-12, after four test maps
  turned out not to reproduce.
- The plan check: one check by the other model, 12-08. Edit time: 12-08. "What the player will see": Fable, 12-08. Limits (question 5): 12-09,
  after T-5875's guessed 100 ms halted it twice. Readers: 12-07, after T-5722 lost two runs to six disagreeing readers. Pricing an added
  step: 12-07, after T-5603. Calls made mid-build at the plan's top: T-6064.
- A task is one landing (12-07, 12-08: a ~1,000-minute task means ~10 runs): "a task should be a one stage thing. if it takes multiple sessions
  to complete that just means the task was mis-sized". Larger tasks going faster: 12-10. Bridge-only stages: DECISIONS 12-07.
- Overlap: T-5761, T-6061, T-6086, T-6087; undeclared changes allowed and docs never listed: 12-10. Shared files gone: T-5728.
- Helpers are Agent-tool subagents: 12-09, reversing 12-08's ban, which came after a measuring helper copied 58 GB. On the board: T-6008.
- Worker permissions: 12-07. Own repro scripts: 12-07; map unit tests: T-6097. Quick answers to a Neon worker: 12-09.
- Parallel UI stages: 12-05. Her messenger: 11-28.

docs/orchestrator/tasks.md:
- Task-filing rules: Anita and Fable, 12-05; no catch-all tasks 12-06; split plans' stages as tasks 12-07; no speed-for-memory swaps 12-09;
  leftovers, her principle first and planned splits 12-10. Fewer, bigger tasks (12-10): "we went overboard with filing tasks".
- Held while its tree exists: T-6063. Wording quoted in the ask: 11-28.

docs/orchestrator/landing.md:
- Development is the default: 11-27. No long-lived branches: 11-29, DECISIONS; bridge-only slices: DECISIONS 12-07.
- One adversarial review: 12-06, 12-08. Sim's review at "Code written", no second full one: 12-07, T-5739; its brief's wording 12-10, PLAN CHANGE
  12-11 (four refusals that day came from unsettled review fixes).
- Fix findings when found (11-28, refined 12-06): "to keep it simple we can just do them when we find them".
- Retyping a taken-back rule: 12-09, after a whole-file `git checkout` dropped the other orchestrator's uncommitted line.
- Not done stops it: T-5839. The close check: T-5851, T-5893, T-6142. Live worker guard: T-6142. Never routed around: 12-08, after T-5841 and
  T-5845.

docs/orchestrator/traps.md:
- 60 GB free (11-24): otherwise "we will be in a perpetual state of clearing".

docs/orchestrator/handover.md:
- Two standbys (12-09): "theres no way to do auto successors from automatic event? ... lets always have 2 standbys. for each of the normal
  orchestrator and the world data"; "if there's two standbys there's two" (no list file). Names (12-09): "its confusing which ones are standbys
  ... which ones are active and which ones are finished". A missing one isn't gone: 12-09, two live standbys were taken for lost and replaced.
  Taking A before B: 12-10. Replacing the used standby moved into /takeover's step 3b (12-16, after a new world
  orchestrator asked her to click a standby card): "this is a repeated issue so could you please ensure that whatever
  information you need to start handovers is read by all new orchestrators?"
- Nothing of hers gets lost: 12-07, after six answers were missed; no writing her words down as they come: 12-09.
- A handed-over session asks nothing (12-09): "dont ask questions once you're done as a session. then the question remains open and theres like
  a notification icon i can't remove without answering you".
- Successors start in the app: 12-08. Check an hour in (12-11): "chekc in with them an hour after they start and if they are stalled on some
  workflow thing, try to help them clear it ... it might just be ... a wrong command that they're using differently from normal orchestrators";
  "like if they're not advancing quickly, or like only running one task at a time, even that is not good, we should ideally be doing a couple
  at a time".

docs/orchestrator/track.md:
- Beta exit conditions: 12-12. Not each update (12-12): "'beta exit condition' does not mean 'publishing more betas exit condition' ... 0.5.0.1 is
  just another beta". Repair load (12-12): "the one time repair load should have a spearate goal i'd say, of like roughly ~5min".
- 0.5.0.3 includes features (12-14): "this next push 0.5.0.3 can maybe include more of the actual features like what we discussed. and also of
  course the remaining bugs we have filed". It replaced "No new v0.5 features" and "Until they hold, no new track feature starts".
- The stable point of the rework chain was reached 12-07. The lane: 12-06; up to three structural stages: 12-07; two that move routes: 12-12.
- A single track is the only real unit, and all of it in 0.5: 11-29. No unplanned divergences, brittle tests: 12-05.
- Watch track workers closely (12-06): "track workers are the main priority ... watch them carefully because their failure rate is like 90%".
- `invariant fix`: 12-03, its step 3 changed 12-07 with the scene library. Refused workers: T-5577, T-5738, T-5754.

docs/orchestrator/player-reports.md:
- Lost accounts (12-07): "what would people gain from stealing an account". Nobody drafts a reply: 11-23.

docs/orchestrator/publish.md:
- 8800 every 6 hours at most (12-10): "lets not do 8800 rebuilds unless its been at least 6 hours since the last one or i explicitly ask for
  it". Never behind browser checks: 12-05. Trees start before the WASM rebuild: 12-07.
- Text and translation sweep: 12-02. Release branch and publish timings: 12-13 (DECISIONS Tooling and process; deploys take longer than
  estimated). Server deploys: 11-28. Don't ask when to publish: 11-24.

## The rule files, 2026-12-24 (T-7698)

The quotes, dates and stories that stood in the rules when the files were cut. Each entry is headed by the rule's words. Quotes are hers;
dates without a year are 2026.

How rules are written:
- A rule says what to do, nothing else (12-24, on moving her words to this file): "yes history file, in general i dont like having my quotes
  everywhere". The cut itself: "yes make cuts".
- A new rule pays its way: 12-07.

trainworld/CLAUDE.md:
- You are the owner and long-term maintainer: clean, durable code before target dates, 12-03.
- Reports go to the orchestrator: a cap of about 4,000 characters, 12-12; the tool refuses over 40 lines or 6,000 characters.
- Anything meant for Anita assumes she has seen nothing: 12-06.
- A time saving as a percent: 11-23.
- Words: "one-way track" 12-15; "reverse" 11-24; "turn back" 12-06; "v0.4 turning" 12-12. Save and reload, so players don't have to save
  themselves: 11-28.
- No "uses less memory" item when overall memory rose: 11-24, it isn't right from a player's side.
- Goals: a plan that would make one less true goes to her at planning (12-17: she has to be made aware); landing it needs her yes (12-17):
  "in general u should ask me". The gap is never written as a rule (12-17): "we shouldn't add them as rules ... and we should file tasks to
  fix them". The close check takes her answered ask (12-16): "my manual approval can allow landing a task even if it makes one goal worse".
  Performance goals count only a slowdown of about 2x for about 10% of players: 12-14. The exception for work that helps other goals a lot
  was dropped 12-24: "yes drop exception".
- Priorities P1 to P4: 12-12. Is a follow-up worth doing: 12-10. A left task states what the rest would still give a player: 11-30.
- You may change a file your launch didn't list: 12-10.
- A failing test: 12-14, replacing 12-10's stricter rule. Listing each changed expected result, one repeat for your own slip, and a check that
  fails on master too: 12-21.
- Nothing may open a window on her screen: 11-25.
- Read before you run (11-24): agents "get a lot more mileage by thinking about actual code than by trying to test". Unify the rule instead of
  adding a branch: 12-03. Simplest model first (12-07): "simplicity is very necessary".
- No --help to learn a script (12-11): "stop using '--help' that generally doesn't exist"; a pipeline script without it ran its default and
  made a freeze.
- Testing and measuring budget: 11-24. The full Rust suite when routes or capacity move: 12-08. The figure diff at landing: 12-07. Benchmarks
  run by a worker with the core hold: 11-28; never from the orchestrator's own session: 12-08.
- Question what looks wrong: 12-15, after T-6665's design round patched around a rule it should have kept; odd old numbers 12-09, after
  T-5685's 45-minute reversal charge turned out to be an old ranking trick; think for yourself 12-21.
- Unit tests only when they save more time than they cost: 11-28.
- A bug she reported: don't rebuild her steps when the cause is already visible, 11-24; on her save or diagnostics, and screenshots mean
  both are downloaded, 12-10.
- Old saves test only conversion: 12-14. Saves were first "a nicety, no real migration effort" (11-11); goal Saves 1 (12-22) replaced that.
- Performance: no bit-exact rule, 11-24. Count work, time only before releases (12-21): "lets just time before releases ... and just try to
  count work". Cores Auto and a picked count: 11-25. A speedup that shifts riders is the orchestrator's to decide (12-24): "decide and tell
  me"; before, a shift over 1% was her call.

docs/orchestrator.md, Current settings:
- Agent count (12-19): "lets try to keep a good number of tasks going in parallel. especially sine we're no longer juts working on track tasks".
- Opus until 12-25 (12-21): "lets switch a bunch more tasks to use opus. we got a free reset that expires on the 25th".
- Opus effort is medium for everything (12-22): "lets do everything on medium since we do have fallbacks / reviews".
- Helium (12-20): "we can use helium xhigh effort on simple routine well scoped tasks. and maybe other stuff thats very well defined"; in
  Sonnet's place (12-21): "have helium do whatever we currently use sonnet for, unless that introduces a lot of friction".
- Read-only investigation by Neon (12-20): "i'd like it going forward".
- Who does the close check: 12-21.
- No Fable (12-21): "lets not use fable for anything we can just use opus 5.6 in its place". Planning sessions were the exception from 12-23 to 12-24: "i want long term planners to be opuses. i initially wanted them to be fables but changed my mind."
- Command output cut at 8,000 characters: 12-21. Claude memory off for trainworld: 12-15.
- The tooling freeze ran 12-07 to 12-14: a tooling change only if it deleted more than it added or closed a real data-loss risk.

docs/orchestrator.md, Your own context:
- Push at 50 unpushed commits, and a refused push holds nothing: 12-17.
- Short final messages: no code blocks (12-18): "i dont like how you're formatting this question ... it's hard to read". Written out whole
  (12-17): "give me the question and give me enough context for me to know what it's talking about and to make an informed decision".
- Ping her about the open ones (12-22): "you should be periodically pinging me about open questions".

docs/orchestrator.md, Choosing what to start:
- Aim for 2-3 track tasks at once (12-16): "lets also try ot have 2-3 track task srunning at the same time rather tahn 3-4"; "keep multiple
  ... track tasks running smoothly without many conflicts".
- A simplification slot (12-20): "ok sure we can trial that".
- A release holds nothing else up (12-20, a repeat): "you should still be starting work. for after the cut. i dont know why i have to tell
  you this every time"; (12-23): "please dont hae any completely dead time. in general".
- World data holds nothing back for more than about 30 minutes: 12-20, after T-7253 and the 0.5.0.5 cut waited 2 h on an Indonesia run: "in
  general do not wait for world data more than like 30 minutes. i think we are able to pause all world data runs and not lose that much".

docs/orchestrator.md, Her standing calls:
- A rule is never decided alone (12-16): one of her most common answers is "you are adding something that is the only sane reading of what is
  already there".
- No hotfixes unless she calls one (12-15): "generally we dont do hotfixes. if something is clearly liek really bad i can tell and i will say
  we should do a hotfix".
- Rule wording she approves is plain (12-16): "i don't like how you omitted the rule text ... so i have to scroll back up to find it"; (12-18,
  on R33): "i do want context. it's just that you presented it as a block when it should have been on more lines".
- World data stays out of your messages (12-16): "dont messae me about world data stuff".
- Diagnosis before rerun: by another model than the builder, and what it may touch, 12-15. A second PATCH finding makes a design round: 12-21.
- Test builds and speed tests an agent asks for (12-23): "can do test builds and speed tests without asking each time".

docs/orchestrator.md, Your own cycling:
- This session keeps going through its compactions: a trial from 12-21 ("ok lets do that"), kept for good 12-24: "yes keep going in one
  session. we can restart ~daily normally yeah". It replaced sessions of 2.5 to 5 hours (11-30) and handing over at 500k.
- Before one (12-21): "i dont want u going crazy checking urself ... just update handoff periodically".

docs/orchestrator/agents.md:
- Anita's laptop (12-22): the orchestrator "probably shouldnt be micromanaging ssh".
- Goals are checked at planning: 12-17, after T-6726's join refusal reached landing on an ack: "this should have been brought up to me at
  planning stage".
- Track rules are approved at planning: 12-15. Three Helium reads of each simulation plan: 12-20.
- "Like it is now": 12-14, after "43% like current" became 43% and made lines thinner.
- A fresh worker, not another resume: T-6551, 12-14, over 800 steps in one conversation.
- Test groundwork lands first: T-6551, 12-14, 11 failures from raw fixtures (T-6583).
- Worker permissions (12-24): "yes allow after check. if the checker thinks its on the fence u should err on the side of asking me". Before
  that, one file said tell her after and another said ask her first.
- UI briefs, the zoom sweep: 12-17, after T-6900's three-zoom sheet missed a 4x jump at 15.5.
- Her messenger (a tab on a second Claude account that passed her words on) was dropped 12-24: "no i dont use messenger tab, we only se one
  claude accoutna t a time, its simpler that way".

docs/orchestrator/tasks.md:
- On the fence about whether something is worth a task, ask her first: 12-22.

docs/orchestrator/landing.md:
- The landing agent (12-22): "land: yes". Landing simulation trees together (`--and`): 12-21, kept 12-24, T-7324.

docs/orchestrator/plan-check.md:
- Question 1, no old model kept beside the new (12-20): "we should not be maintaining old models. if we are replacing a system, we need to
  include in the plan a plan to delete the old one". Exceptions a player wouldn't miss: 12-22, after T-7496's last stop shift-click.
- Question 2, edit time: 12-08.

docs/orchestrator/planning-session.md:
- A planning session she talks to (12-23, after T-6730, trips abroad): "i think this planning agent thing went quite nice. so i guess lets make
  this a pattern that we can do in the future."
- Don't relay its reports to her (12-23): "u dont have to relay stuff from trips abroad session, i message them directly".

docs/orchestrator/track.md:
- Settle track cases from the principles (12-15): "i feel like you're asking me about specific cases again. i think this is how we start
  slipping".
- Structural and small track tasks run together (12-15): "lets drop the lane rule ... we should be prioritizing this core track work, not
  putting it behind everything".

docs/orchestrator/traps.md:
- Never clear the pre-T5548 world copy: kept indefinitely 12-14, on Drive only 12-20.

docs/orchestrator/handover.md:
- Standbys read the docs at once: 12-18. Never ask her to start or click one: 12-16, a repeat.
- Worker trees are cleaned up at each handover: 12-15; every 12 hours: 12-23.
- Close what she answered in chat before handing over: 12-14, the light fill, answered to orchestrator 15, was still open two sessions later:
  "you've asked me this before".
- A workaround written into the handoff files a task to remove it: 12-14, the sandbox's rebase staging, noted 12-12 and done by hand until
  T-6584.
- A handed-over session still answers her questions (12-15): "please stop refusing my messages"; "a handed over tab can answer questions but
  should not start additional work". It starts no new work: 12-15, one started a track-rules trim the successor had already started.
- The Windows watchdog task is off: 12-20, after it opened a terminal successor when she started her computer: "they started in a terminal
  which i dont like, so could we just have disable this automatic startup / accoutn swap so that i can have control over that?"

docs/orchestrator/player-reports.md:
- Never ask her to get a save or diagnostics from a player: 12-12 and 12-23.

docs/orchestrator/publish.md:
- When to rebuild 8800 (12-14): "i dont mind if you guys break 8800 in general. lets just do this in general"; (12-23): "normal practice is to
  rebuild 8800 once every 6 hours".
- `?published=1` on 8800: 12-22, a false alarm on 0.5.0.6.
- The old-saves list before 0.5.1 didn't block it (12-23): "ideally ... but it's not a must".
- A check that fails on the release branch isn't excused: 12-22, one that stopped the game in some browsers was nearly shipped twice.
- She reads the unpublished changelog on the board: 12-23. The start-menu line is hers (12-20): "i update it on the board every time".
- Never say when an update will go out (12-23): "i've said many times that you shoudl not give time estimates of when update should be deployed
  unless i ask".
- The full speed test (12-20): "we can choose to explicitly do this full process rarely when we really need it ... mostly just for like update
  deploys i think, or after changing something that we think probably would affect it".
- Never judge speed on New York's real network (12-23): "it's a small save and not at all representative of what players build".
- The first edit on a save with many cities, checked at releases (12-23): "sure, yes". Edits timed at releases, moved from goal P1: 12-23; edit
  speed is fine as it is: 12-22.
- Never judge against a record from another day: 0.5.0.4 read 74% more CPU on 12-20 than on 12-19.
- Never publish with a city mid-rebuild: 12-07.
- Changelog review before she is told (12-24): "please sort / do normal pass over changelog before bringing it to me". Light smoke only: 12-14.
- Wiki pages on hold: 11-21, a player made a fan wiki; the last build sits in artifacts/trainworld/wikisite/site-hold.

docs/orchestrator-world.md:
- Its own orchestrator (12-07): "ok yeah we can split off world data into its own orchestrator".
- A sync alone owes no 8800 rebuild: 12-10. Write to the trainworld orchestrator only when blocked: 12-08, it is busy; "if you're just gated on the
  trainsworld orchestrator please juts ping the trainsworld orchestrator and say like im blocked on this".
- Never edit code yourself (12-21): "yes lets bolck world data from editing code and leave scratch unblocked".
- Demand discussions are yours: 12-09. Player priority (12-08): "like 70% of players just play in japan". Priorities are yours (12-13):
  "theyre mostly just to help you keep track".
- 6 cores, a ceiling (12-09): "your limit is that you are allowed to use 6 cores, i don't care how you use them. if japan takes more you should
  be using 6"; (12-10): "if ur stuk with a 6 core run and u need 2 more, just wait, its fine".
- A new country's docs are their own task (12-18): "sure final docs can be their own small task".
- A country with no survey (12-13): the range "shouldn't move from where we have it now unless u confirm with me". Commute reach: 12-15.
- Farm and family workers (12-18): "only for countries moving forward"; (12-20): Canada off, "7% fine" (table:
  artifacts/trainworld/scratch/vul1220/table.csv).
- A country whose fit can't get near its census goes to her: 12-07. Fit levers weigh a commute by distance only: 12-08.
- No piecemeal rebuilds (12-13, for airports): "can we stop doing airport rebuilds? ... we're going to have to rebuild these areas with no cut so
  we should be doing them together with no cut procedure"; (12-15, for all): "in general *all rebuilds* should be no cut". A held job is work to
  prepare (12-18): "we should actually prepare the 'no cut' fit for each of these so that when we do the small fixes we also do the 'no cut'
  conversion ... we should have these prepared"; the next country isn't held up (12-18): "why is the queue idle?"
- One task per country: 12-10, splitting T-3033. Before asking about a design, read her answers: 12-23, after T-6730's 5% and border jumps, both
  answered 12-17, were asked again.
- Test small before hours (12-08): "please try to fix things before starting runs that go for hours. test small."
- Look at every run at 5 minutes and 2 hours (12-08): "if you see something weird u should act"; (12-10): "just in case"; "lets just diagnose any
  step that takes over an hour". A shipped job leaves the queue file: 12-10.
- Queue failures reach you (12-09): "a failure *at any point* inside the runner should alert who staretd it. please."; "if unclear, just alert
  some orchestrator who can figure it out". A big flow shift is told to her: 12-08.
- No strict order between countries (12-12): "we do europe if we're ready to, we do whatever else is already ready to go if europe is not ready
  to go and we have free cores". Plan ahead (12-17): "lets try to always have stuff planned ahead of time".
- Pausing for a landing (12-20): "ok in general do not wait for world data more than like 30 minutes. i think we are able to pause all world data
  runs and not lose that much"; the main orchestrator "should be able to pause these basically whenever to land higher prio stuff".
- Stalled asks: 12-07, after Spain sat blocked two weeks. A rebuild is named by country and city: 12-07.
- Before a region's run: 12-15, after Indonesia's solve swept in Mexico and two zones parked mid-group. Never against "10 km" (12-16): "i dont care
  about 10km because we are not using that in any actual game version". Expected results ship (12-15): "please dont wait for my approval if
  something is as expected. you can just keep going"; "theres no reason for run results to block future work in other places". A low share over
  10 km, down to 0.09 (12-21): "accepting coutnries urself with these conditions is fine yes. in general, not jsut for today".
- A major world change gets a changelog item (12-19, after the no-cut switch shipped in 0.5.0.4 without one): "in general we should be adding
  changelog items for major things like this"; "dont want to hold up release juts for the future"; (12-22): "if a major change was leftout of
  changelog we can reotroactively put it in where it should be".
- Start your own successor (12-09): "its extremely important that you do that on your own without me telling you. sometimes i will not be here and
  you absolutely need to ensure that that happens without me here"; in the app (12-09): "everything in app".
- One job per country (12-24, her yes to the wording): replaced "No piecemeal rebuilds" when she called the no-cut rebuild "completely done". The shorter file: "yes can replace world data ruels with shorter".
- No standbys (12-25): "oh yeah we no longer need standbys since we're just autocompacting." Replaced "Two standbys always" in handover.md and the 500k hand-over in orchestrator-world.md.
- "A timed speed run holds nothing back": Anita 2026-12-27: "i think "quiet computer" is not really worth holding up work for hours. it's kind of
  unavoidable. lets please not take this into account when deciding whether to start tasks." That afternoon two agents ran while four finished trees
  waited for the 0.5.2.1 speed comparison. The same day: "not starting agents is a repeated issue. something needs to change in a persistent way."
- "A task that can't start for a reason the tools don't see is held" and "If it can't be filled, tell her why." (tasks.md, orchestrator.md; T-8056): Anita
  2026-12-27, on "yes lets do bbetter reminders": "2 and 3 seem good". On a third, "start them all": "a bit strong. idk." The reminders are
  judged on 12-29 (notes/idle-slots-2026-12-27.md).

## A mode is read, never guessed
2026-12-28, Anita, on hearing that demand had counted cable cars as buses because their cabins are small (T-8151): "ok yeah all checks for buses should not depend on cabin size... all mode checks should refer to an actual stored mode..." Places left: notes/mode-inferred-audit.md.

## Track is track
Her 2026-12-25; asked twice.
