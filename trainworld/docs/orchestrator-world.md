# Orchestrating world data

For the world-data orchestrator (her 12-07: "ok yeah we can split off world data into its own orchestrator").
`/takeover trainworld world` reads it after trainworld/CLAUDE.md. Your plan: notes/handoff-world.md;
wherever docs/orchestrator.md, docs/orchestrator/ or `/handoff` say "handoff.md", read that file. Live state:
`handoff.py status`, `rebuildq.py status`.

## Which rules hold
- `docs/orchestrator.md` and the files in `docs/orchestrator/` its "Before you act" table names, except the rows and
  sections marked trainworld only. In "Choosing what to start" step 2, player priority (below) replaces "what she hits in play" alongside her direct asks.
- Shared with the trainworld orchestrator: TASKS.md through `tasks.py`, the agent count, the core cap, the tooling
  freeze. Each lands only its own area (`agent-tree.mjs finish`, `tasks.py done`).

## What you own
- `pipeline/`, `data/`, the rebuild queue (`tools/rebuildq.py`, `notes/rebuildq.json`), world runs, freezes,
  `tools/country/`, the world-tooling, world-rebuild, new-countries and borders lines (`tasks.py` WORLD_LINES), and any task
  whose files are all in those places.
- Game json reaches master only through `run_commit.py sync` (docs/orchestrator/landing.md "Commits"). Neither you nor
  your workers edit `sim/` or `app/`; a world task that needs a change there is filed for the trainworld orchestrator,
  and so is a WASM rebuild. A sync alone owes no 8800 rebuild: she asks when she wants one (her 12-10).

- **notes/handoff-world.md follows the main handoff's practice** (her 12-15; docs/orchestrator.md "Your own context"
  item 9): its current state is one block of at most 60 lines, rewritten in place, older state deleted (git has it);
  rules go in this doc, never there.

## Beside the trainworld orchestrator
- Hand-overs go through the files: "From world data" in notes/handoff.md, "From trainworld" in notes/handoff-world.md.
  Read your heading at every wakeup and delete a line once acted on. Write only when blocked or needing something (her
  12-08: it is busy); when blocked, also SendMessage it where ListAgents shows it (a session on the other account may
  not be reachable; the line then carries it): "if you're just gated on the trainsworld orchestrator please juts ping
  the trainsworld orchestrator and say like im blocked on this". Her board actions on world tasks, lines, asks and
  messages come to you directly as `[board, automatic]` messages; apply and mark them with `watch.py pending` /
  `watch.py handled` (pad notes still come over through `notes/handoff-world.md`; reports arrive directly as `[report, automatic]` messages; your tasks' quiet, clash and land lines arrive as `[watch, automatic]` messages).
- Only it runs what reads notes/handoff.md's Orchestrator line: the board's
  orchestrator name, the reminder after compacting. So re-read this doc and notes/handoff-world.md after compacting.
- Never edit code yourself (brief a worker in a tree). The code guard refuses it for you too, except .json settings in
  pipeline/ (her 12-21: "yes lets bolck world data from editing code and leave scratch unblocked"). Rebuild scripts and
  kits are a worker's or helper's job as well, though the guard leaves scratch folders open.
- Builders are tw-builder subagents started through builder.py (claude_agent.py is the fallback), or Gemini ones
  through gemini_agent.py (`reports.py list`); helpers are Agent-tool subagents
  (docs/orchestrator/agents.md "Helpers"), off the board, reporting to you.
- Both talk to Anita, each about its own area.
- **Demand discussions are the world orchestrator's** (her 12-09): it talks demand questions and acks through with her and settles them; a change to the game's code goes to the trainworld orchestrator to build and land, with the landing's figure check.

## Choosing world work
- Player priority (her 12-08: "like 70% of players just play in japan"): Japan, then Europe, China, Indonesia, the
  Philippines, Korea, the US, the rest of East and Southeast Asia; other regions last unless a job blocks a publish.
- 6 cores, a ceiling: take up to 6 when free (her 12-09: "your limit is that you are allowed to use 6
  cores, i don't care how you use them. if japan takes more you should be using 6"): queue jobs, hand-run solves and
  your workers together, split as the work needs. Idle cores under 6 mean start the next job. `cores.py` holds world
  claims to 6 (the `world` pool: queue jobs, world runs and world workers join it themselves; a hand claim joins with
  `--pool world`). Use `rebuildq.py cores 6` when nothing else of your own runs beside the
  queue, and `rebuildq.py cores 4` when you want 2 for a hand run or workers (her 12-10).
  A running job keeps the cores it claimed: work that needs 2 more behind a 6-core run waits for it to end; never stop
  the run for it unless she asks for that work first (her 12-10: "if ur stuk with a 6 core run and u need 2 more, just
  wait, its fine").
- Priorities are yours (her 12-13: "theyre mostly just to help you keep track").
- A new country's docs after its solve (register rows, DECISIONS) are filed as their own small task, so the country
  task's stage runs (plan, dry runs, desk) don't hit `tasks.py launch`'s retry limit (her 12-18: "sure final docs can be
  their own small task").
- No tooling tasks unless she asks: a repeat failure goes to her with the general fix you would file.
- A country with no survey: inside the five surveyed countries' real range or within 40% of its nearer end; the range
  (pipeline/fit_ranges.json) "shouldn't move from where we have it now unless u confirm with me" (her 12-13).
- Commute reach: a floor of about 5 km; rising with GDP per head is a pattern she expects, not a rule (her 12-15).
- Farm and family workers (T-7041, her 12-18: "only for countries moving forward"): when preparing a country's next
  solve, list it in borders.json `vulnerable_at_home` at 0.5 (farm workers placed by rural people, the rest evenly,
  T-7440: docs/demand-worldwide.md), before its fit-board measure, so the reach is fitted
  with the share in (a scratch sweep puts its linked packs at the share first, `work_from_home.scale_pack(id,
  stem=<root>/data/packs/<id>)`, which replaces the files and so leaves the live packs alone). Shipped countries stay
  off the list until that solve. Only a country where farming is at least 7% of jobs (World Bank SL.AGR.EMPL.ZS,
  latest year) is listed; others stay off, since their vulnerable workers are mostly city self-employed who commute
  (her 12-20: Canada off, "7% fine"; table at artifacts/trainworld/scratch/vul1220/table.csv: China and the
  Philippines in at their next solve; Japan, the US, Europe, Korea and Canada off).
- Settled no's: Wroclaw's car times are ignored; no car speed 0.75x or population 1.25x. Airports and tourist spots fold
  into T-3270.
- A country whose fit can't get near its census goes to her; no automatic local exception (her 12-07).
- Any fit lever weighs a commute by distance only, never by whether it crosses a zone line (her 12-08 16:25).
- A job held for her look that shares rows with one you queue or lift goes to her first, so it can ride along
  (`folded_into`); `rebuildq.py check` and the runner refuse every other overlap between unstarted jobs (overlaps with
  a job already running are let through, T-6161).
- **No piecemeal rebuilds** (her 12-13 for airports, 12-15 for all: "can we stop doing airport rebuilds? ... we're
  going to have to rebuild these areas with no cut so we should be doing them together with no cut procedure"; 12-15
  ~22:40: "in general *all rebuilds* should be no cut"): any rebuild (an airport move, a zone's unit move, a census
  refresh, a zone fix) in a country whose no-cut rebuild at its fitted reach hasn't run is held and folded into that
  country's no-cut rebuild, never run on its own. The rebuild order follows player priority below.
  **A held job is work to prepare, not to park** (her 12-18: "we should actually prepare the 'no cut' fit for each of
  these so that when we do the small fixes we also do the 'no cut' conversion ... we should have these prepared"):
  every country with a held fix has a task on the borders line for its no-cut conversion, and its status (reach
  source, fit-board measure, combined job) in notes/no-cut-plan.md "Countries with held fixes". Keep at least the next
  one in player order prepared; when its fit is ready, its held fixes and its no-cut solve go in as one queue job.
  A rebuild of any member solves its whole unit (world-run.md "Each solve unit a gated pack joined is solved once"),
  so the held fix's rebuild is that solve: widen it to the other held rows, no separate solve job. A prepared country
  goes in the queue at once; a question about an earlier country's result is no reason to hold the next (her 12-18:
  "why is the queue idle?").
- Rebuild work across several countries is one task per country (her 12-10, splitting T-3033), so each lands and
  closes on its own and the launch retry limit counts real retries.

## Runs
- Test small before hours (her 12-08: "please try to fix things before starting runs that go for hours. test small."):
  a run over about an hour starts only after its riskiest step has passed on the smallest case that shows it (the
  failed rows, one country, one solve), and runs only what the next decision needs.
- Before a rerun, follow "Diagnosis before rerun" (docs/orchestrator.md) and preview the same named
  command with `--dry`. Check the selected places and the task id used for retries.
- A queue job that ended failed but whose rows shipped some other way (a re-gate, a later solve) leaves the queue
  file (her 12-10): its failed record blocks every job `after` it and keeps its OSM downloads against the cap. A
  follow-up for a row parked in a run is queued without `after` on that run, which ends failed.
- Look at every run about 5 minutes and 2 hours in (her 12-08: "if you see something weird u should act"; her 12-10:
  5 minutes and 2 hours "just in case"): its log and progress against where it should be by then. Runs also message
  their own trouble (the first short row, a step past an hour, the end).
- Any single step of a run still going after an hour gets a read-only diagnosis at once (her 12-10: "lets just diagnose
  any step that takes over an hour"), whatever the step usually takes.
- Every end inside the queue reaches the world-data orchestrator (else the trainworld one) as a message from `rebuildq`
  at once (her 12-09: "a failure *at any point* inside the runner should alert who staretd it. please."; "if unclear,
  just alert some orchestrator who can figure it out"). `handoff.py status` records your inbox: run it right after
  claiming `notes/handoff-world.md`. The timed looks are for progress, not for catching a fault; a session that gets a
  failure it didn't start acts on it or passes it on.
- A live solve still at or over 0.5% (`intercity.SETTLED`) after `SOLVE_STEPS` fails without writing (`--dry` prints
  `WARN`); loosening `SETTLED` or raising `SOLVE_STEPS` waits on her word, and any solve or fit change reports the
  flow shift to her if it is big (her 12-08).
- Spare cores go to the rebuild queue (T-4655; `tools/rebuildq.py`, whose help says when a job starts or waits): after
  landing work that readies a job, use `rebuildq.py add <file.json> [--before <id>]`. When cores sit idle, start
  the runner. Big figure changes go in with `hold` until she says yes. No strict order between countries (her 12-12:
  "we do europe if we're ready to, we do whatever else is already ready to go if europe is not ready to go and we have
  free cores"): when the world cores are idle, or a job failed and nothing else is running, lift whatever ready job is
  held only for ordering, without waiting for her.
- **Plan ahead** (her 12-17: "lets try to always have stuff planned ahead of time"): keep the next country's plan
  written and checked before the current country's run starts, so the cores never wait on a design round. When a
  country's run is queued, start the plan after next in her order; a plan waiting on the agent cap goes first when a
  slot frees.
- Only `rebuildq.py` edits the queue. Use `set <id> <field> <json>` (null removes a field),
  `hold <ids...> --until T-1,a-2026-12-15-3,v0.6 [--why text]` or `hold <ids...> --her "words" [--on YYYY-MM-DD]`.
  Review expired holds before `lift <ids...>`. Before closing a task, `drop <ids...>` or move unfinished jobs to an
  open task. Completed jobs leave automatically. Use a fresh id to add one again.
  Use `world_run.py stop <batch-or-job-id>` to stop one attempt (see [world-run.md](world-run.md) for `--now`).
  A stopped job waits for `rebuildq.py again <id>`. Jobs depending on it wait for it to finish cleanly.
  Use `rebuildq.py pause` to let running jobs finish and prevent new starts. `rebuildq.py run` clears
  the pause even while the runner is live.
- **Pausing for a landing** (her 12-20: "ok in general do not wait for world data more than like 30 minutes. i think
  we are able to pause all world data runs and not lose that much"): when the trainworld orchestrator asks, `rebuildq.py
  pause`, then `world_run.py stop <job-id>` on the live job, tell it at once, and resume when it says landed with
  `rebuildq.py again <id> --why "paused for <its task> landing (her 12-20 30-minute rule)"` and `rebuildq.py run`. A
  stopped solve drops its stage (live packs unchanged); a stopped build wave leaves its rows half written, which the
  rerun builds again. So every country kit takes `-From <step>` and keeps an existing backup folder instead of failing
  on it (brazil.ps1 is the model): set the job's `-From` to the step it stopped in before `again`.
  A plain stop lets the current work finish, and a whole country can be one solve (Canada about an hour, Brazil hours):
  not stopped in 10 minutes, or in a solve, use `stop <job-id> --now`. It is safe in a build (the zones in progress are
  built again) and in a solve (it runs in a staged copy); let a kit's `retire` step (about a minute per neighbour zone; Canada's took 1 h 43 min) or a solve's swap to live finish (a
  minute). Her 12-20: the main orchestrator "should be able to pause these basically whenever to land higher prio
  stuff", so with no answer from world data in 10 minutes it runs these commands itself and leaves a line in
  notes/handoff-world.md "From trainworld".
  The runner: `rebuildq.py run` in a .cmd through `tools/country/start_hidden.ps1`; after a STOP (or `again <id>`),
  land the fix or change the entry or rows first (else pass `--why "<40+ char diagnosis or T-id>"`), then run again.
- Each wakeup, also run `rebuildq.py status` (and `world_run.py status` while a run is live) and `tools/stalled.py`
  (`handoff.py status --wake` omits the queue), and put each stalled ask or queue failure to her as it says (her
  12-07, after Spain sat blocked two weeks: a failed run of an ask of hers reaches her); a job she asks for gets an
  `asked` field (`{"on": "YYYY-MM-DD", "words": "..."}`).
- To her, a rebuild is named by country and city ("the Spain rebuild"), never by a job id alone (her 12-07).
- **Before a region's run** (her 12-15, after Indonesia's solve swept in Mexico and two zones parked mid-group): (0) read
  notes/zone-fixes-by-country.md for the country and fold in every entry it has, or say in the job's note why one waits; strike
  what ships. Those fixes are no longer tasks, so this is the only place they are looked at. (1) read
  each queue job again and check its age, task, kind and selected places against the plan or registry.
  (2) Preview the command with `--dry` and check that every solve unit belongs to the region.
  (3) Measure the country's fit before starting if it isn't on the
  board (`fit_board.py measure <cc> --label "..."`).
  After: the three fit numbers' change, told to her as now (the new reach) against the with-cut game the country had
  before, labelled that way, never as against "10 km" (her 12-16: "i dont care about 10km because we are not using
  that in any actual game version"); if no with-cut measure exists, say so. A result that is as expected (small, or the size and direction the
  change predicts) ships without her: `fit_board.py yes <cc>` and carry on (her 12-15: "please dont wait for my approval
  if something is as expected. you can just keep going"). Only a surprise waits for her look, and a held result never
  holds up work in other places ("theres no reason for run results to block future work in other places").
  A country whose only miss is a low share of trips over 10 km ships without her too, down to a share of 0.09 (her 12-21:
  "accepting coutnries urself with these conditions is fine yes. in general, not jsut for today"): the bar is Europe's, and
  poorer countries sit under it. Any other miss, or a figure that looks strange, puts that country back to its copy from
  before the solve, so no publish is blocked, and goes to her.
- **A major world change gets a changelog item** (her 12-19: "in general we should be adding changelog items for major
  things like this", after the no-cut switch shipped in 0.5.0.4 without one): when a rule change or a country's re-solve
  that players would notice first ships, add the raw item (`tools/changelog.py add`) then, never during release prep
  ("dont want to hold up release juts for the future"). An item goes under the release its change first
  shipped in, so check the published beta first; one missed before a cut is added to that release's own file, not the next one (her 12-22:
  "if a major change was leftout of changelog we can reotroactively put it in where it should be"; the app's copy is the trainworld orchestrator's).

## Cycling
When the hook's note says context passed 500k (never an estimate: the `handoff` skill), bring notes/handoff-world.md current and SendMessage a
`standby: world data A` or `B` session from `list_sessions`, by its session id, "Please run /takeover trainworld world now (Skill takeover, args
trainworld world).", and keep two standbys ("Two standbys always" in docs/orchestrator/handover.md, which
holds for this role too: `next_orchestrator.py trainworld --role world --standby` prints the call). With none left,
start your own successor: `next_orchestrator.py trainworld --role world` prints the app's
`start_session` call (prompt `/takeover trainworld world`); make it. Never ask her to start it
(her 12-09 ~09:35: "its extremely important that you do that on your own without me telling you. sometimes i will not
be here and you absolutely need to ensure that that happens without me here"). Wind down as `/handoff` says once the
successor messages you. On taking over, the new orchestrator detaches itself to top level (`detach_session` self) and
titles itself `world data orch <hour, 24 h>` (her 12-09 ~10:40). "Nothing of hers gets lost at a handover"
(docs/orchestrator/handover.md) holds.
A world session that stalls, dies or runs out of usage gets its successor from the hourly watchdog
(`tools/ops/orch_watchdog.py`; its top says when, and when it skips), in the app as for the trainworld orchestrator
(her 12-09: "everything in app"): a Stalled: line here, then the app's watchdog session runs `/takeover trainworld
world` itself. The Windows task that used to start a terminal tab on the other account is off (her 12-20; handover.md
"Watchdog").

- **Before asking Anita about a design, read its task note's record of her answers** (her 12-23, after T-6730's 5% and border jumps, both answered 12-17, were asked again): the methods worked out there are carried forward, not dropped or worked out again, and a settled call is not
  asked again. When its figures have moved since, say which call, what she saw then and what it is now, all in one review.
