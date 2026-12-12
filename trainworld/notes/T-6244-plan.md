# T-6244 plan: an old save shows its own converting card before the loading card

Read-only plan, 2026-12-11, against master 341c7bcf9, with T-6243's tree (t6243, mid-probe) read for what it posts.
Paths are under `trainworld/app/src/` unless they start with `trainworld/` or `sim/`. Her design (12-11): a panel that
looks like the loading card, shows only the conversion with its own bar, then the normal card as now; time left may jump
when a new step starts. In the beta only if it lands within about 60 min (see "Estimate").

## Simplest model and invariant
- **Invariant: a counted load step (sim/src/progress.rs `step_of`) is a stretch of converting an old save, and only
  conversion code posts one. The page keeps one record per load, the last counted post (unit, done, of, when its stretch
  began, its bar place). While the game's network has not reached the demand pool, a load with a record shows the
  converting card from it; the network's arrival drops the record and starts the normal card fresh.**
- **The one place that decides "this save needs converting"** is the sim's conversion code itself: `lay_old_passing` posts
  a count only when some station carries the old passing bit, `mend_cycles` only when there are old lines to mend. The
  page stores the fact once, as that record (game/loading.ts `converting`); nothing on the page reads the save level
  or step names to guess it. A 0.4 save with nothing to convert never shows the card.
- Bar = the stretch's units done, `barPlace(bar, done / of, true)` (never back). Time left = measured pace,
  `leftOf(gone x of / done, gone)` with `gone` the time since the stretch began; none before the first unit is done.
  Both are the shared helpers in game/loadBarCore.ts (no copy, no curve, no guess).
- **Units: stations, then lines.** The lines to mend are found only after the passing tracks are laid (`mend_old_cycles`
  checks each line on the network the passing tracks leave), so no total for both exists when the conversion starts.
  So each stretch is its own count and the bar empties once, when the lines start, under a count that names its unit
  ("559/559 stations", then "0/147 lines"). A single bar over both would need the lines' count up front (not known) or
  a share for each stretch (a guess); a bar that stays full during the lines (keeping place) would sit at 99% for minutes.
- Stretch = (unit, of): a counted post with another unit or total starts a new stretch, its own bar from empty.

## Changes
- **sim/src/progress.rs**: `pub enum Unit { Stations, Lines }` (a `key()`: "stations", "lines"). `step_of(name, unit, k,
  n)`; module doc: a counted step is an old save's conversion and the page shows the converting card for it. The wasm
  `emit` calls `twLoadStep(text, unit, done, of)` (`""`, 0, 0 for a plain step); the text is formatted in `post` as now,
  so the native log, its tests and the diagnostics' text don't change. The 1 s throttle stays.
- **sim/src/track/passing.rs `lay_old_passing`**: the one counted post for stations (see "What T-6243 must keep").
  `passing_batch`'s per-station count becomes a plain step if it is still counted after T-6243.
- **sim/src/track/wasm/mend.rs `mend_cycles`**: `step_of("mending old lines", Unit::Lines, k, lines.len())`.
- **sim/src/track/loops.rs `lay_old_loops`**: its count becomes one plain step ("old passing loops"): it is in the
  "everything else about 6 s" of T-6243's Korea figures, and a third stretch of a few seconds would only flash.
- **workers/clockGround.ts** `loadStep(step, unit = "", done = 0, of = 0)`: sends `count: {unit, done, of}` when
  `of > 0`. The `twLoadStep` global is the same function. **workers/protocolState.ts `FromClock`**: the `loadStep`
  member gains `count?: { unit: "stations" | "lines"; done: number; of: number }`.
- **workers/clockClient.ts `receiveMessage`** `loadStep` case: `noteClockStep` as now, and `noteConverting(msg.count)`
  when present.
- **game/loading.ts**: `converting` (one record, with the game wait's `seq`), `noteConverting` (same stretch: set
  `done`; else a new record, `since` now, `best` 0), `endConverting()` (stamps the record's `endedAt` = now),
  `convertingNow()` (the record if its seq is this load's and it has no `endedAt`) and `convertedAt()` (its `endedAt`
  for this load, else 0). `LoadProgress` gains `count?` (the record's unit, done, of). The game wait's own `since` is
  left alone (the long-load chime, loading.ts:178, still counts from the pick).
- **game/loadBarCore.ts `Stage`** + "convert"; **game/loadBar.ts `STAGE_TEXT`** + `convert`.
- **workers/demandProgress.ts `jobProgress`**: in the `!netIn` branch, with `convertingNow()`: `fraction` and `leftMs`
  from the record as above, step `STAGE_TEXT.convert`, `count` set; the job's own `Wait` is not ticked. Everything else
  in `jobProgress` unchanged.
- **workers/demandClient.ts `submitNetwork`**: `endConverting()` right after `takeGameLoadHold()` returns true, so it
  runs whether or not a job exists then (check: placing it at the job carry missed a null job and `key === lastKey`).
  The carry of `since`, `best`, `anchor` happens only when `convertedAt()` is 0. **`newJob`**: `since` =
  max(its figure today, `convertedAt()`) (check: `newJob` alone takes `gameWait().since`, the pick, so the card would
  open at 50% and `rememberWait` would count the conversion). So the normal card starts from an empty bar at the
  conversion's end, by either path, and its remembered wait leaves the conversion out.
- **ui/LoadingScreen.tsx `LoadingCard`**: with `load.count`, the left of the line under the bar shows the count text in
  place of the percentage; the time left as now.
- **Docs**: docs/ui-panels.md "Loading": one bullet for the converting card (counted steps, units, bar per count, the
  normal card after). docs/architecture.md (the `loadStep` line, about :609) and docs/code-map.md (`src/progress.rs`):
  counted steps carry a unit and show the converting card. DECISIONS.md, loading: the bar per count and why (no total
  for lines before the passing tracks are laid).

## What T-6243 must keep (it lands first: {after:T-6243})
- One counted post for the stations over the whole of `lay_old_passing`: `of` = stations carrying the old bit, fixed;
  `done` = stations settled (tracks laid, or given up as a set of one that breaks a line, or refused by
  `passing_ops`), only growing. Posted at 0 before the first set, and after each set is decided. The plain "one edit
  for N stations" post sits between, so the 1 s throttle never drops a settled count.
- No other counted post inside it: the per-station gather count in `passing_batch` restarts for every half, so it must
  be a plain step (or T-6244's builder makes it one at landing). "passing tracks one at a time" goes in T-6243 anyway.
- If T-6243 lands with other posts, T-6244's builder adjusts those lines in passing.rs; nothing else of T-6243's is read.

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `progress::step_of` | sim/src/track/loops.rs:471; passing.rs:474, :493 (master; t6243 tree :513, :532); wasm/mend.rs:107 | progress.rs |
| `twLoadStep` | sim/src/progress.rs:76 (extern); workers/clockGround.ts:644 | clockGround.ts |
| `loadStep` message | workers/protocolState.ts:955; clockClient.ts:1053, :1055, :1072; clock.worker.ts:279, :325; clockSaveOpen.ts:306, :333 (plain, unchanged) | protocolState.ts |
| `noteClockStep`, `clockStepNow`, `loadStepNow` | clockClient.ts:346, :439, :442, :551, :1068, :1073; ui/LoadingScreen.tsx:191; game/diagnostics.ts:35 | unchanged (text as now) |
| `LoadProgress`, `loadProgress` | LoadingScreen.tsx:83, :184; StatusTag.tsx:227, :244; editNote.ts:203; lineFigures.ts:67; points.ts:114, :130; DemandSelector.tsx:96; demandTrace.ts:47; demandClient.ts:485 | game/loading.ts (`count` optional: none of these read it but the card) |
| `Stage`, `STAGE_TEXT` | loadBar.ts:7; LoadingScreen.tsx:85, :113; StatusTag.tsx:62, :244; demandProgress.ts:122, :137, :147, :273; demandTrace.ts:47 | loadBar.ts |
| `job.since` carry, `newJob` | demandClient.ts:427 (`newJob`), :589 (`takeGameLoadHold`), :651 (`submitNetwork`); demandProgress.ts:197 (`newJob`), :228 (`rememberWait`) | demandClient.ts |
| `barPlace`, `leftOf` | reused, unchanged | loadBarCore.ts |
StatusTag.tsx:244 shows "Loading city data" for any non-demand step; the tag shows only when the card is closed or a load
is quiet, and the converting card can't be closed (`canDismiss` needs `STAGE_TEXT.demand`): left as is.

## Deletes
```
loops.rs     lay_old_loops' counted post (one plain step)
passing.rs   passing_batch's per-station count, if T-6243 leaves it counted
```

## What the player will see
Her Korea save (565 stations with the old bit, 147 old lines to mend; T-6243's native figures, about 1.5x in the browser):
- Pick it: "Loading 0%" while the save opens, as today (seconds).
- The passing tracks start: the card now reads "Converting save from v0.4", the bar empty, "0/559 stations" under it,
  no time yet. With T-6243's halving the first sets take a few minutes before any station is settled.
- As sets settle the count and bar jump ("280/559 stations", half the bar) and a time left appears from the pace so far
  ("About 4 min left"), counting down between and moving when a set lands faster or slower.
- Stations done, a few seconds, then the bar empties once: "0/147 lines", then "12/147 lines, About 3 min left". The time
  left goes up here (the lines weren't in it): her OK.
- After the last line the bar sits near full while the track model is derived again (about 40-60 s); the time shown is
  the pace's floor, a fifth of the lines' time, so about "About 40 s left".
- Then the normal card exactly as today, started fresh: "Loading city data 6%, About 2 min left", and so on.
- A save from this beta, or a 0.4 save with no old passing tracks and no old lines to mend: no converting card.
- Opened with trips off (`?trips=off`, e.g. a community light view): no demand pool, so no `jobProgress` and the card
  stays "Loading 0%" through the conversion, as today (check). Out of scope.
- The bar's hover (reused): "42% loaded" over "Converting save from v0.4".

## Player text (old -> new)
- (none) -> `loadBar.convert` "Converting save from v0.4" (her starting point, kept)
- (none) -> `loadBar.convertStations` "{done}/{of} stations"
- (none) -> `loadBar.convertLines` "{done}/{of} lines"
- Reused unchanged: `loadBar.fewSeconds`, `loadBar.seconds`, `loadBar.oneMinute`, `loadBar.minutes`, `loadingScreen.loaded`.
- Each new key gets a context.json line. Edge: a save from a 0.5 test build before 12-01 also says "from v0.4"; the only
  public builds are 0.4 and this beta, so I'd keep it.

## Edit time and derived state
- **Edit time:** none. Load only (`progress` posts only inside `TrackApi::load`); one record updated per post (at most
  one a second per step) and read each 0.1 s tick while the card is up. No scan, nothing per edit or preview.
- **Derived state:** one record, the last counted post, overwritten by each post and dropped at the network's arrival;
  nothing derives it and it derives nothing kept.

## Production files
- `trainworld/sim/src/progress.rs#Unit#step_of#post#emit#load_step`
- `trainworld/sim/src/track/passing.rs#lay_old_passing#passing_batch`
- `trainworld/sim/src/track/wasm/mend.rs#mend_cycles`
- `trainworld/sim/src/track/loops.rs#lay_old_loops`
- `trainworld/app/src/workers/clockGround.ts#loadStep`
- `trainworld/app/src/workers/protocolState.ts#FromClock`
- `trainworld/app/src/workers/clockClient.ts#receiveMessage`
- `trainworld/app/src/game/loading.ts#LoadProgress#noteConverting#convertingNow#convertedAt#endConverting`
- `trainworld/app/src/game/loadBarCore.ts#Stage`, `trainworld/app/src/game/loadBar.ts#STAGE_TEXT`
- `trainworld/app/src/workers/demandProgress.ts#jobProgress`
- `trainworld/app/src/workers/demandClient.ts#submitNetwork#newJob`
- `trainworld/app/src/ui/LoadingScreen.tsx#LoadingCard`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-panels.md`, `trainworld/docs/architecture.md`, `trainworld/docs/code-map.md`, `trainworld/DECISIONS.md`

## Done command, tests, check
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (signature change; native log text unchanged, so
  load_timing_tests and T-6243's test read the same lines); `agent_cargo.py wasm`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/gates.mjs --change feature`.
- No new unit test: the bar and time are `barPlace` and `leftOf`, already covered by checks/load-bar-model.mjs.
- **One game run** (budget "App logic"): copy `C:\Users\anita\Downloads\trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save`
  to `artifacts/trainworld/scratch/t6244/fetched/`, open it with `node trainworld/checks/play.mjs` (how-to at its top),
  Auto cores, own port and cores claim. Start it as soon as the WASM is built; write the docs while it runs. Screenshots:
  (1) mid-conversion, once the count is past 0 with a time left; (2) the first frame of "Loading city data".
  Stop rule: the card's title is the converting one from the first counted post until the network arrives, the count
  never goes back within a stretch, and the normal card then starts from an empty bar. Report the first settled count's
  time, the stations and lines stretches' lengths, and the shown time left at each against the real end.
- Changelog: one raw item, area loading: "Opening a save from v0.4 shows its own bar while the save is converted,
  counting stations, then lines, before the usual loading bar."

## Estimate and builder
- Similar: T-6202's build 20.8 min (Opus, +201/-240, the same load-bar files, no WASM); T-6179's final run 132 min
  (the progress hook itself, WASM, review fixes, a big-save game run); T-6184 14.1 min (Sonnet).
- This: about 25-30 min of code (four Rust lines and a small enum, about 60 lines of TS, three strings, docs), 5-10 min
  for the cargo test and WASM build, then the Korea run: after T-6243 its conversion is about 560-840 s natively, so
  about 14-21 min in the browser, most of it overlapping the docs and gates.
- **About 55-70 min. Not safely inside 60:** it fits only if T-6243 makes the Korea conversion run under about 12 min
  in the browser. The code alone fits easily; the check run is what sets the time.
- **Builder: Sonnet** (the files and every "what happens when" are settled here; success is two screenshots and a
  count). Starts after T-6243 lands.

VERDICT: simplest. One bar over stations and lines together without a restart would need the lines' count before the
passing tracks are laid, which the sim can't know; anything else is a guessed share. If she minds the bar emptying once,
T-6252 (mend in seconds) makes the lines stretch a flash.
