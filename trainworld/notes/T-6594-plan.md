# T-6594 plan: the city in view loads on its own solve, at any time (landing A)

**Call made mid-build, 12-18 20:57 (orchestrator, answering t6594's question 1):** OK to all three; they follow the plan's invariant (the focus pool belongs to the zone in view, and its wait never depends on other cities). Outside the hold the load in hand waits on viewedSet only; needed stays under the hold. Partial focus figures count as unsettled until that zone's last focus round or the main pool's final. A viewed zone whose focus pool was evicted reopens for questions until the main pool covers it. Express each as part of the one 'zone in view' rule, not as extra branches, and say in your report where each lives. Question: "T-6594: packs.needed includes every reached city, so dropping markets and focus finals alone can leave jobProgress waiting for unrelated cities. I would use viewedSet outside the hold for the load in hand and leave needed under the hold. Also pub.unsettledZone becomes false on the first focus estimate without pub.unsettled (cache miss), and fshown survives pool eviction. I would count partial focus figures as unsettled and reopen an evicted viewed focus zone for questions until the main pool covers it. OK, or keep the literal predicates despite the waits?"

**Call made mid-build, 12-18 21:01 (orchestrator, answering t6594's question 2):** OK to both: one live source for cellModes and legsKey (stored modes first, then the zone's published focus round), and focusSoon retried when station footprints arrive or the side job clears. But this is the second round of reader fixes: if you find a third reader that needs its own patch, stop and report the readers in a list instead, so the plan can give them one shared source. Question: "T-6594: cellModes and legsKey read only fshown, never focusAsked, so an answer-only cached city with no stored modes still asks CACHE_VERSION for sums. I would include its published focusAsked round in the common live source for these two readers and notify askTurn on that round, keeping stored modes first. Also retry focusSoon when unknown station footprints arrive and when the side job clears, since the blocked view may not change. OK?"

**Call made mid-build, 12-18 21:50 (orchestrator, to n6594):** The landing's close check (Opus) refused T-6594: artifacts/trainworld/review/close-check-T-6594-2026-12-18.md. Your fix 4 made unsettledZone count every non-final main-pool figure as unsettled (round 2 after the card, edit previews), with a cityVersion exception. The mid-build answer covered only partial FOCUS figures: they count as unsettled until that zone's last focus round or the main pool's final. Main-pool rounds keep exactly the meaning they have on master, so an edit's preview never shows a city as loading. Narrow unsettledZone to that and drop the cityVersion special case; if the review's finding 4 can't be fixed that way, stop and report the case. Then npm run check, the worker tests, gates.mjs --change fix, and one short rerun of the Vienna pan on the tree (seconds and screenshot), and report.

**Calls before build (orchestrator 19, 12-18 21:10):** fold in every fix in notes/T-6594-check.md (PASS WITH FIXES); where one conflicts with the plan below, the check wins. Landing B (the loading card going early) is dropped: her 12-15 answer keeps the card until the game is ready (a-2026-12-14-66). T-7065 is the level-change follow-up.

Serves goal P3 ("The city you're looking at loads without waiting for the rest of the save"). Read first:
notes/city-load-scale-2026-12-14.md (the measured run). No track rules touched: 0 rows added, 0 removed.

## What the code does now (the cause)

The queue is already ordered by the camera. `planSolve` (demandWorkerPlan.ts, `firsts`/`rank`, T-393) puts the
cluster holding `first` (the zone in view) ahead, and `dispatch` (demandClientSolve.ts) sends `first`/`next`.
Jumping the queue does not help, because the unit that jumps is a **rider cluster**: every zone joined by lines,
with its market part (`IntercityApi`). On her North America save that is 157 zones plus 176 s of market work on one
worker, and a round shows only when every worker has it (`go`). So whatever a city waits on in the main pool
grows with the save. Three places make a city wait there:

1. **Panned to after the load** (Vienna, and `kce` in her 12-18 17:51 diagnostics): the zone becomes a load in
   hand (`DemandProgress.jobProgress`). Its items are the city **plus every market pack wanted** (`marketsMissing`:
   541 items for one city, 1 + 540), each "loaded" only when open in every main solving worker (`loadedBy`), and
   `dispatch` waits for all of them (`DemandClientPacks.allOpen`). Then it is "solved" only at the main pool's round
   of a whole solve (`doneRound`). Her 17:51 file: `kce` read "Loading data" about 35 s, then "Calculating trips in
   264 cities" from 102 s to 432 s, behind solve v1 ("zone opened", 264 zones, final 348 s after sent).
2. **The focus pool, which is the fix that already exists, is not there**: it starts only at a game load
   (`DemandClient.submitNetwork` -> `DemandAside.startFocus`) and ends early (`DemandAside.retireFocus`, T-2495
   at the main pool's round 0; T-2533 as soon as a kept result's network is sent). After that a pan has no pool.
3. **With a kept result shown** the pool shows nothing and stops at round 0 (`hideFocus`, `publishFocus`,
   `focusTarget`, all gated on `cacheShown()`), even for a zone the kept result lacks (`cachedCities`).

**Her 12-18 20:45 Vienna screenshot.** "Loading data..." with a hover of only "About 2 min left". The load-in-hand
tag is "Loading data" with no dots and its hover starts "Loading Vienna, N%. Loading city data". A hover of only the
time is the dotted tag (`StatusTag`, `statusTag.loadingDataDots`): Vienna has figures, most likely from the kept
result, but its bubbles wait for a worker that holds it (`bubblesWaiting`: `cellModes` answers null until a solve
of the main pool has the zone), timed by the whole solve (`afterChangeLeft`). The other reading, the trips queue,
is case 1 above, seen in her 17:51 file. Both wait on the same thing, the main pool's whole solve, and **one fix
covers both**: the focus pool answers the zone's figures *and* its questions (`cellModes`, `ask`, `target`
already route to it for a zone shown from it). Her 20:45 diagnostics would settle which tag it was (the "LOAD IN
HAND AND WHAT THE TAG SAID" lines of `tools/diag_report.mjs`).

T-6926 is **not** the same fault: it is a worker-side `behind` test parking a `wait: true` question while any job
is pending, so a dropped job can leave a question unanswered. One line, its own task; it can ride in the same
builder run as a separate change if the orchestrator wants, but this plan does not need it.

## Simplest model and invariant

**Invariant: a zone in view, or the city view's zone, that the newest network reaches and that has no settled
figures from the main pool (or, with a kept result shown, no main-pool round to answer its questions) is solved
alone in the focus pool, and its load (zone bar, grey, tag, load in hand) ends at that solve's last round. Nothing
a zone waits for names another zone or a market.**

The model: the focus pool belongs to the zone in view, not to a game load. It starts when such a zone exists,
solves it (`only: [id]`, no market, its reach view), and ends when no zone waits on the main pool and its solve in
hand is done (one idle rule replacing T-2495's and T-2533's two early ends). The main pool goes on as now in the
background and its final replaces the focus figures (`endFocus` at the final, as now).

Why nothing simpler works: reordering the main queue further cannot beat a cluster that is most of the save;
cutting clusters smaller changes figures (riders of other zones on shared lines) and is T-5382's long cure; a
different "loaded" test with no solve behind it would show a city with no trips. The pool is already built and
proven (New Haven 1.6 s, T-2045); this only removes the conditions that keep it from running.

**The card and the held clock are not in this landing** (landing B, below): they wait for her answer.

## Changes (landing A, T-6594)

- `DemandAside.focusTarget` becomes the one predicate: view zone, then city view's zone, each only if
  `solveNeed(latest)` has it and `pub.unsettledZone(id)` (or, kept result shown and `cachedCities` has it, the
  main solve has no round of it, as `focusComing` tests now). Not only during a load; the `cacheShown()` gate
  narrows to zones the kept result covers.
- `DemandAside.focusSoon`: with no pool alive and a target, start one (`startFocus`), under `refineAside`'s guard
  (no side job in hand or timed, `asideJob`/`asideTimer`; never beside `apool`, T-4220). Small devices and
  `?perfOff=focus` keep no pool, as now (`roughSoon` stays their path).
- `DemandAside.retireFocus`: one rule. The pool ends (figures kept, `stopFocusPool`) when `focusTarget` is null and
  its solve in hand has shown its last round (a cache-covered zone: round 0, its questions answered,
  `retireTimer`'s 1.5 s linger kept). Delete the T-2495 "main pool's estimates as far" test and the T-2533
  "same network's solve sent" test.
- `DemandAside.publishFocus` and `hideFocus`: the "kept result shown, answer only" branch applies only to zones
  in `cachedCities`; a zone the kept result lacks shows its focus rounds and settles (`focusZones` true).
- `DemandProgress.jobProgress`: outside a game load's hold, a load in hand whose cities all have a focus final of
  the newest network shown (`focusZones` true and `fshown` of `latest()`) ends there (`endJob`); market items are
  never what a city's load waits on outside the hold. Under the hold, unchanged.
- `DemandProgress.zoneProgress`: a zone in `pub.unsettled` with a focus final shown gets no bar or wait.
- `DemandClient.submitNetwork`, `demandFocus.ts` top comment, `demandClientCache.ts` comment at `hideFocus`'s
  call: the "a game load's pool" wording goes.
- docs/demand-runtime.md, paragraph "The focus pool" (and the "loading card and the held clock" sentence before
  it): the pool is the zone in view's whenever the main pool has nothing settled for it; when it ends; the kept
  result case per zone. The "It ends sooner (T-2495)" part goes.

## Readers, from a search (owner: `DemandAside`, which alone writes `fpool`, `fshown`, `focusZones`)

| Thing | Readers (file:line) |
|---|---|
| `focusZones` | game/demand.ts:429 (def), :435 `viewUpdating`; ui/StatusTag.tsx:40, :63, :77; workers/demandClient.ts:467; demandClientPublish.ts:514, :683-685; demandAside.ts:729, :736, :842, :939, :970, :992-994 |
| `fshown` | demandClient.ts:467; demandClientPacks.ts:451 (`solvedShown`, needs `fpool` alive: after the idle end a focus-settled zone reads as not solved there, so `isBare` may answer from the bare copy; the builder checks `solvedShown` keeps `fshown` without the alive test); demandClientPublish.ts:166, :682-684; demandQueries.ts:352, :390, :846 |
| `fpool` alive | demandClient.ts:340, :408; demandClientPacks.ts:451, :824-825 (view pack posted to it, any time it is alive: right as is); demandClientSolve.ts:203 (`roughSoon` bails); demandQueries.ts:290, :471 |
| `retireFocus` | demandClientPublish.ts:278, :294; demandClientSolve.ts:273, :358, :656; demandAside.ts:926, :929, :946 |
| `startFocus` | demandClient.ts:666; demandClientPacks.ts:238-241; demandAside.ts:675 |
| `hideFocus` | demandClientCache.ts:233 |
| `pub.unsettled` | demandClient.ts:510; demandClientPublish.ts:80, :322, :513-514, :702; demandProgress.ts:118, :143-144; demandQueries.ts:376 |
| `fretiredAt` | demandAside.ts:787, :795, :800 only (debug) |

No check or tool reads `fretiredAt`, `flog` or `focusZones` (searched checks/ and tools/).

## Deletes

- `retireFocus`'s two early ends (T-2495, T-2533) and `fretiredAt`.
- The `cacheShown()` gates in `focusTarget`, `publishFocus` and `hideFocus` for zones the kept result lacks.
- `marketsMissing` as a wait of a load in hand outside the hold.

## What the player will see

On a big save, a city you pan to after the game has loaded gets its own trips, bubbles and mode split in about
its own time (seconds on New Haven or Vienna, longer on New York), with no "Loading data" or "Calculating trips"
for it while the rest of the save is still being calculated. Its figures leave out trips to other cities and
other cities' riders on shared lines until the whole save's calculation lands and replaces them, as the city in
view already does during a load. Lines through it keep the figures they had. No new strings.

## Not asked for

- Landing B, the card and the clock (her call). Ask Anita: when the city in view's own trips are in during a game
  load, should the loading card go then? I'd keep the clock paused until the whole save is in (lines elsewhere
  read no riders and income is wrong for minutes otherwise), with the top tag saying "Calculating trips in N
  cities". About 30-40 min once she answers; its own task.
- After the load, a level change (coarse to fine) counts as a city edit (`DemandClientPublish.solveDone`,
  `localEdits`) and starts the idle refresh, a whole-save solve (220 s on 1 worker in the 12-14 run). Not needed
  for the invariant; it takes cores, not the city's wait. Own task, about 20 min, Sonnet.

## Edit time and derived state

No whole-world scan in a loop. Per pan: one pack download, one open in one worker, one solve of one zone. The pool
lives longer after a load: one worker, about 0.1 GB plus up to three zones (T-2495's figures), only while a zone
waits. Derived state: `fshown`/`focusZones` stay as now, cleared by `endFocus` at the main final and on a new
network; no new copy.

## Production files

- trainworld/app/src/workers/demandAside.ts#focusTarget#focusSoon#startFocus#retireFocus#publishFocus#hideFocus#focusComing#fretiredAt
- trainworld/app/src/workers/demandProgress.ts#jobProgress#zoneProgress
- trainworld/app/src/workers/demandClientPacks.ts#solvedShown
- trainworld/app/src/workers/demandClient.ts#submitNetwork (comment only)
- trainworld/app/src/workers/demandFocus.ts (top comment only)
- trainworld/app/src/workers/demandClientCache.ts (comment at `hideFocus`'s call only)
- trainworld/docs/demand-runtime.md ("The focus pool")
- changelog: one item (loading): a city you look at on a big save loads in seconds after the game has loaded.

## Done command, test, budget

Budget row "Loading, memory": typecheck, the one game run below, and the orchestrator's one `perf_bench` NYC run
(memory and bytes first). No unit test: nothing here is a pure rule a test would hold better than the run.

- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- **The game run** (her save, `C:\Users\anita\Downloads\trainsworld-north-america-day-856.save`, 12-18, copied to
  `artifacts/trainworld/scratch/t6594/`; Auto cores; 4 cores held; master and this tree, same driver). Open it as a
  file over a new game (cold, no kept result), wait for the card, then at once pan to the first zone of
  `pub.unsettled` that has stations, and later to a reached European city (Vienna if her lines reach it). For each
  pan record seconds from the pan to (a) the zone leaving `zoneLoads`, (b) `focusZones` true, (c) `loadProgress`
  null. **Measurement: seconds from the pan to that city's trips, master against the tree.** Stop rule: on the
  tree the settling solve's `flog` entry names that one zone and its `Solve` has `markets: []`, and (a) comes at
  that entry's last round, not at the main solve's; master's figure in the same run is the reference.
- A second open from her slot (kept result shown), pan to a zone the kept result lacks: same three figures.

## Estimate

About 100 minutes: build 60-75 (T-4501, the city view's zone taking the focus pool, took 40-43 min a run), the
game run on the North America save 25. One landing. Builder: Astra (app code, no sim/). Landing B and the refresh
fix are separate tasks.

VERDICT: simplest
