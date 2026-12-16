# Where some rules came from

The rules themselves live in `trainworld/CLAUDE.md`, `docs/orchestrator.md` and the maps skills. This file keeps the
dates and the incidents behind them, moved out of those files on 2026-11-20 and 2026-11-23 (T-4115) so the rules
read shorter. Grep it;
don't read it whole. Add a line when a rule is added for a reason worth remembering.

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
