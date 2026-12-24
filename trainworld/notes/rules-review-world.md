# T-7698: the new docs/orchestrator-world.md

For the world-data orchestrator (Anita 12-24: "yes make cuts"; quotes and dates go to the history file). The old file is 19,861 characters, this one
12,252. When it goes in: put the text between the two lines of ===== in `docs/orchestrator-world.md`, add the history entry below it to the end of
`notes/rule-history.md`, take the "World data" section out of `docs/orchestrator/traps.md` if it is still there (its four lines are now at the end of "Runs"),
and lower the file's limit in `RULE_FILE_CHARS` (`tools/tasks.py`) to 13,000.

Changed by the world-data orchestrator 12-24: "No piecemeal rebuilds" was written for the no-cut conversion, which she called completely done on 12-24; it is
now "One job per country", with what still holds.

Dropped, not moved: the tooling freeze (it ended 12-14); the handoff's 60-line rule (`tasks.py check` enforces it); how builders and helpers are started
(`docs/orchestrator/agents.md`); "a session on the other account may not be reachable" (one account now). Its hand-over at 500k stays as it was: her
answer about going on in one session was to a question about the trainworld orchestrator.

=====
# Orchestrating world data

For the world-data orchestrator. `/takeover trainworld world` reads it after trainworld/CLAUDE.md. Your plan: notes/handoff-world.md;
wherever docs/orchestrator.md, docs/orchestrator/ or `/handoff` say "handoff.md", read that file. Live state: `handoff.py status`,
`rebuildq.py status`.

## Which rules hold
- `docs/orchestrator.md` and the files in `docs/orchestrator/` its "Before you act" table names, except the rows and
  sections marked trainworld only. In "Choosing what to start" step 2, player priority (below) replaces "what she hits in play" alongside her direct asks.
- Shared with the trainworld orchestrator: TASKS.md through `tasks.py`, the agent count, the core cap. Each lands only its own area.

## What you own
- `pipeline/`, `data/`, the rebuild queue (`tools/rebuildq.py`, `notes/rebuildq.json`), world runs, freezes,
  `tools/country/`, the world-tooling, world-rebuild, new-countries and borders lines (`tasks.py` WORLD_LINES), and any task
  whose files are all in those places.
- Game json reaches master only through `run_commit.py sync` (docs/orchestrator/landing.md "Commits"). Neither you nor
  your workers edit `sim/` or `app/`; a world task that needs a change there is filed for the trainworld orchestrator,
  and so is a WASM rebuild. A sync alone owes no 8800 rebuild: she asks when she wants one.

## Beside the trainworld orchestrator
- Hand-overs go through the files: "From world data" in notes/handoff.md, "From trainworld" in notes/handoff-world.md. Read your heading at
  every wakeup and delete a line once acted on. Write only when blocked or needing something; when blocked, also SendMessage it.
  Her board actions on world things, reports and watch lines come to you directly as automatic messages; apply and mark board actions
  with `watch.py pending` and `watch.py handled`.
- After compacting, re-read this doc and notes/handoff-world.md: the reminder is only the trainworld orchestrator's.
- Never edit code yourself (brief a worker in a tree; the code guard refuses it, .json settings in pipeline/ excepted). Rebuild scripts and
  kits are a worker's or helper's job too.
- Both talk to Anita, each about its own area. **Demand discussions are yours**: talk demand questions and acks through with her and settle them;
  a change to the game's code goes to the trainworld orchestrator to build and land.

## Choosing world work
- Player priority: Japan (about 70% of players), then Europe, China, Indonesia, the Philippines, Korea, the US, the rest of East and
  Southeast Asia; other regions last unless a job blocks a publish.
- 6 cores, a ceiling: queue jobs, hand-run solves and your workers together (`cores.py` holds the `world` pool to 6; a hand claim joins with
  `--pool world`). Idle cores under 6 mean start the next job. `rebuildq.py cores 6` when nothing else of yours runs beside the queue, `cores 4`
  when you want 2 for a hand run. Work that needs 2 more behind a 6-core run waits for it to end; never stop the run for it unless she asks for that work first.
- Priorities are yours.
- A new country's docs after its solve (register rows, DECISIONS) are their own small task.
- No tooling tasks unless she asks: a repeat failure goes to her with the general fix you would file.
- A country with no survey: inside the five surveyed countries' real range or within 40% of its nearer end; the range
  (pipeline/fit_ranges.json) moves only with her yes.
- Commute reach: a floor of about 5 km; rising with GDP per head is a pattern she expects, not a rule.
- Farm and family workers (T-7041), only for countries moving forward: when preparing a country's next solve, list it in borders.json
  `vulnerable_at_home` at 0.5 before its fit-board measure (docs/demand-worldwide.md; a scratch sweep first sets the share
  on its own packs, `work_from_home.scale_pack(id, stem=<root>/data/packs/<id>)` with `<root>` the scratch root: without `stem` it
  rewrites the live pack). Only where farming is at least 7% of jobs (World Bank SL.AGR.EMPL.ZS):
  China and the Philippines in; Japan, the US, Europe, Korea and Canada off. Shipped countries stay off until that solve.
- Settled no's: Wroclaw's car times are ignored; no car speed 0.75x or population 1.25x. Airports and tourist spots fold
  into T-3270.
- A country whose fit can't get near its census goes to her; no automatic local exception.
- Any fit lever weighs a commute by distance only, never by whether it crosses a zone line.
- A job held for her look that shares rows with one you queue or lift goes to her first, so it can ride along
  (`folded_into`); `rebuildq.py check` and the runner refuse every other overlap between unstarted jobs (overlaps with
  a job already running are let through, T-6161).
- **One job per country**: a country's small fixes and its solve go in as one queue job, since a rebuild of any member solves its whole unit.
  A country still on the old commute curve (the one-zone ones, notes/no-cut-plan.md) gets its commute reach in borders.json first and moves over
  in that job. Every country with a held fix has a task on the borders line; keep at least the next one in player order prepared, and queue it
  when ready. A question about an earlier country's result doesn't hold the next.
- **Before asking Anita about a design, read its task note's record of her answers**: the methods worked out there are carried forward, and a
  settled call is not asked again. When its figures have moved since, say which call, what she saw then and what it is now, in one review.
- Rebuild work across several countries is one task per country, so each lands and
  closes on its own and the launch retry limit counts real retries.

## Runs
- Test small before hours: a run over about an hour starts only after its riskiest step has passed on the smallest case that shows it (the
  failed rows, one country, one solve), and runs only what the next decision needs.
- Before a rerun, follow "Diagnosis before rerun" (docs/orchestrator.md) and preview the same named
  command with `--dry`. Check the selected places and the task id used for retries.
- A queue job that ended failed but whose rows shipped some other way (a re-gate, a later solve) leaves the queue
  file: its failed record blocks every job `after` it and keeps its OSM downloads against the cap. A
  follow-up for a row parked in a run is queued without `after` on that run, which ends failed.
- Look at every run about 5 minutes and 2 hours in: its log and progress against where it should be. Any single step still going after an
  hour gets a read-only diagnosis at once.
- Every end inside the queue reaches you (else the trainworld orchestrator) as a message from `rebuildq`, once `handoff.py status` has recorded your inbox (run it right after
  claiming the handoff). A session that gets a failure it didn't start acts on it or passes it on.
- A live solve still at or over 0.5% (`intercity.SETTLED`) after `SOLVE_STEPS` fails without writing; loosening either waits on her word, and a
  big flow shift from a solve or fit change is told to her.
- Spare cores go to the rebuild queue: `rebuildq.py add <file.json> [--before <id>]` after landing work that readies a job. Big figure changes go
  in with `hold` until she says yes. No strict order between countries: when the world cores are idle, lift whatever ready job is held
  only for ordering.
- **Plan ahead**: the next country's plan is written and checked before the current country's run starts, so the cores never wait on it.
  Once a country's run is queued, start the plan after next; a plan waiting on the agent cap goes first when a slot frees.
- Only `rebuildq.py` edits the queue. Use `set <id> <field> <json>` (null removes a field),
  `hold <ids...> --until T-1,a-2026-12-15-3,v0.6 [--why text]` or `hold <ids...> --her "words" [--on YYYY-MM-DD]`.
  Review expired holds before `lift <ids...>`. Before closing a task, `drop <ids...>` or move unfinished jobs to an
  open task. Completed jobs leave automatically. Use a fresh id to add one again.
  Use `world_run.py stop <batch-or-job-id>` to stop one attempt (see [world-run.md](world-run.md) for `--now`).
  A stopped job waits for `rebuildq.py again <id>`. Jobs depending on it wait for it to finish cleanly.
  Use `rebuildq.py pause` to let running jobs finish and prevent new starts. `rebuildq.py run` clears
  the pause even while the runner is live.
- **Pausing for a landing**: when the trainworld orchestrator asks, `rebuildq.py pause`, then `world_run.py stop <job-id>`, tell it at once, and
  resume when it says landed with `rebuildq.py again <id> --why "paused for <its task> landing"` and `rebuildq.py run`. Not stopped in 10
  minutes, or in a solve: `stop <job-id> --now` (safe in a build and in a solve, never in a kit's `retire` step or a solve's swap to live).
  Every country kit takes `-From <step>` and keeps an existing backup folder (brazil.ps1 is the model): set the job's `-From` to the step it
  stopped in before `again`. With no answer from you in 10 minutes the trainworld orchestrator runs these itself and leaves
  a line under "From trainworld".
  The runner: `rebuildq.py run` in a .cmd through `tools/country/start_hidden.ps1`; after a STOP, land the fix or change the entry first
  (else `--why "<40+ char diagnosis or T-id>"`).
- Each wakeup, also run `rebuildq.py status` (and `world_run.py status` while a run is live) and `tools/stalled.py`, and put each stalled ask or queue
  failure to her as it says; a job she asks for gets an `asked` field (`{"on": "YYYY-MM-DD", "words": "..."}`). To her, a rebuild is
  named by country and city, never by a job id alone.
- **Before a region's run**: (0) read notes/zone-fixes-by-country.md for the country and fold in every entry it has, or say in the job's note why
  one waits; strike what ships: it is the only place those are looked at. (1) Check each queue job's age, task, kind and places
  against the plan or registry. (2) Preview with `--dry` and check that every solve unit belongs to the region. (3) Measure the
  country's fit if it isn't on the board (`fit_board.py measure <cc> --label "..."`).
  **After**: tell her the three fit numbers' change against the with-cut game the country had before, labelled that way, never against
  "10 km" (say so if no with-cut measure exists). An expected result (small, or the size and direction the change predicts) ships without her (`fit_board.py yes <cc>`), and so does one whose only miss is a low share of trips over
  10 km, down to 0.09. Any other miss or strange figure puts that country back to its copy from before the solve, and goes to
  her; it never holds up work in other places.
- **A major world change gets a changelog item** (`tools/changelog.py add`) when it first ships, never during release prep, under the release it
  shipped in; one missed is added to that release's own file (the app's copy is the trainworld
  orchestrator's).
- Workers can't run `rebuildq.py check` or anything on main's data: run those yourself at landing, never in a brief.
- fit_board and realauto need plain `python` (no -I).
- `start_hidden.ps1` over a live runner starts nothing and says nothing: read the runner log's last line after a restart.
- `world_run.py solve --dry` prints members only (about 9 minutes): check a solve's units with `intercity.solve_units` read directly.

## Cycling
When the hook's note says context passed 500k, bring notes/handoff-world.md current and SendMessage a `standby: world data A` or `B` session, by its
session id from `list_sessions`, "Please run /takeover trainworld world now (Skill takeover, args trainworld world)." With none left:
`next_orchestrator.py trainworld --role world` prints the `start_session` call; make it. Never ask her to start it: she may not be here.
On taking over, detach yourself to the top level (`detach_session` "self") and title yourself `world data orch <hour, 24 h>`.
Wind down as `/handoff` says. Standbys and the watchdog: docs/orchestrator/handover.md, which holds for this role too.
=====

## For notes/rule-history.md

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
