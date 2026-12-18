# T-6960 plan: trains on an exact line's way back draw with riders (gap left by T-6957)

**Call made mid-build, 12-18 02:29 (orchestrator, answering t6960's question 1):** schematic --fix, with --note 'follow-up of unreleased T-6956, T-6957' so the batch pass can fold it with c775. Question: "T-6960 plan calls for changelog area lines but changelog.py add rejected that invalid area. Available areas include schematic, demand, scheduling, track and other. I would use schematic --fix since the change shows riders on the map and train panel. Which area should I use?"

**Call made mid-build, 12-18 02:35 (orchestrator, to t6960):** Neon review findings: artifacts/trainworld/gemini/t6960-review.md (FIX, 1 finding). Fix it, rerun typecheck, the lineRuns tests and the gates, and report. A failing test: fix your own code and carry on; ask before changing a test's expected result or loosening a check.

Planner p6956, 12-18, read-only, against master 333297ee3 plus notes/T-6957-plan.md (T-6957 building in tree t6957).
Paths under `trainworld/app/src/` unless they start with `sim/`. Nothing here was run.

Goals: none made less true. "Lines and trains on the map" 4 ("Trains are always drawn on the track they run on") is
untouched: only which load a train reads changes, never where it is drawn.

## Simplest model and invariant
- **Invariant: a trip's loads are numbered on run 0's stretches (the sim's `trip_loads`, and every stroke's `stretch`,
  which widths, hovers and the train shader all read). Run r's stretch j reaches that numbering through one rule,
  T-6956's `lineRuns.ts#run0Cover`: `run0Stretch(stops, back, r, j)` is j on run 0 and the last stretch of its cover on
  run 1 (the one the train enters first), -1 where it covers none; the sim writes each way-back trip's load j onto every
  run-0 stretch of the same cover (the busier where two meet). For a mirrored line the cover is the one stretch
  `n - 2 - j`, so nothing changes for those lines.**
- Why nothing simpler: the shift comes from five copies of `n - 2 - seg` (planOf's `lastStretch - q.stretch`,
  TrainInspector twice, TrainStops, networkTips, stationLife), each also bounding the run by run 0's stop count and four
  of them naming run 1's stops as run 0 reversed. Numbering trip loads per run instead would change the shader, the
  stroke stretches and every width reader for all lines. One helper beside T-6956's is the smallest change.
- The sim's half is T-6957's, not this plan's (the orchestrator sent it to T-6957's running worker): `trip_loads` fills
  each way-back load j onto every run-0 stretch of `LineSvc::stretch_cover(1, j)`, the same cover in Rust. Without it a
  train on a stretch the way back skips through, or on either half of one it splits, would read 0 however the map
  numbers it. Two copies of one small rule across the WASM line; each side's test uses the same shapes. **This plan is
  app-only.**
- Also taken from T-6956 (same panel, same `runStops` fault): rider samples (OneRider, `alightShares`, `runCarry`).

## Changes (app, Astra)
- **game/lineRuns.ts**: new `run0Stretch` on `run0Cover`; delete `paired` (its last readers go here, T-6957 drops
  boarding.ts's).
- **A way-back stretch that covers no run-0 stretch (`run0Stretch` -1)** (Neon check): `game/boarding.ts#tripLoad` treats
  a stretch below 0 on a trip that has an account as 0 riders, never as null (null shows "calculating") and never as an
  index (today -1 would read the trip before's last load). One guard in `tripLoad`, so its four callers stay plain.
  planOf keeps -1 for such a row instead of clamping it to 0 (its `stroke` and the train shader already treat -1 as none).
- **map/networkLines.ts** `buildLines` (`planOf`): a row of run 1 (spine, terminal or turn) takes `run0Stretch` of its
  stretch instead of counting back from the last; the line's run-1 map is built once per line from `l.stops` and
  `l.backRun` (ClockLine), not per row. Alt rows unchanged.
- **ui/inspector/TrainInspector.tsx** `TrainInspector`: the way's stops from `runStops` (the "towards" name and the next
  stop). `OnBoard`: the stretch search and "at its end" on the run's own stop count; own and typical loads through
  `run0Stretch`; its `figuresFit` keeps run 0's count (the figures' layout), not the run's; the OneRider gate loses its
  `paired` test.
- **ui/inspector/TrainStops.tsx** `TrainStops`: the run's own count, stops from `runStops`, loads through `run0Stretch`.
  `alightShares` reads run r's stops at its own offset (0, or run 0's count) and count, as T-6957's `alight_shares`;
  `runCarry` checks each run against its own count, as T-6957's `line_carry` (read it on master before editing).
- **ui/inspector/OneRider.tsx** `OneRider`: stops from `runStops`, `last` from the run's own count; its `runCarry` and
  `alightShares` calls take their new arguments; `pickStops` and `purposeWeights` keep run 0's count (it is the layout
  offset, already right).
- **map/networkTips.ts** `trainTip`: the run's own count, loads through `run0Stretch`. `crowdLines`: a queue's "to"
  station is the last of its run's `runStops` (run 1's is not always `l.stops[0]`).
- **map/stationLife.ts** `startStationLife` (its visible-line scan and `arrive`): run 1's stops are `backRun` with their
  own index where the line has one, else `backStops` (T-3348's beside-platforms, sent only for lines whose runs mirror)
  or `l.stops`, at the mirrored index as today; the in-view test adds `backRun` beside `backStops`; the run's own
  count; loads through `run0Stretch`.
- DECISIONS.md: T-6956's "busiest way-back stretch" entry gains trains. Changelog: one `--fix` item, area lines.

## Readers, from a search (owner in brackets)
- **A stroke's `stretch`, run 0's numbering** [`networkLines.ts#buildLines` (`planOf`)]: unchanged readers, now true for
  way-back rows too: networkLines.ts:664, :947, :1138-1139, :1202, :1262, :1288; demandLayers.ts:221; lineAhead.ts:114-133;
  trackHover.ts:82, :99, :248, :416-418; trafficBands.ts:95; tripView.ts:603-621; renderer.ts:650;
  rendererTrains.ts:242-251; rendererShaders.ts:1649, :1660 (`u_stretch`); ribbonSlots.ts:94, :214; strokeLod.ts:118,
  :163, :236, :283; bandConstants.ts:518-519.
- **Trip loads, run 0's numbering** [sim `boarding.rs#trip_loads` writes; `game/boarding.ts#tripLoad` reads]:
  rendererShaders.ts:1654, :1656, :1662; rendererTrains.ts:361-389; boarding.ts:330 (`trainStands`); TrainInspector.tsx:88,
  :102-106; TrainStops.tsx:97; networkTips.ts:85; stationLife.ts:243-245 (the last four through `tripLoad`, whose new
  guard covers -1).
- **Run r's stations** [`lineRuns.ts#runStops`, from T-6956]: TrainInspector.tsx:37, TrainStops.tsx:94, OneRider.tsx:58,
  :80, networkTips.ts:133, stationLife.ts:202-210 (which keeps `backStops` for mirrored lines; `backStops` and `backRun`
  are each sent only for one kind of line, snapshot.rs:454-459, stateRowsParts.ts:671-672).
- **`runCarry` / `alightShares`** [TrainStops.tsx]: TrainStops.tsx:95-96, OneRider.tsx:45-46.
- **`paired`** [lineRuns.ts]: TrainInspector.tsx:138, TrainStops.tsx:89 (here); boarding.ts:26 (T-6957); the rest T-6956.
- **`stretch_cover`** [sim service.rs, T-6957's]: its `trip_loads` only. Nothing here reads it.

## Deletes
- `n - 2 - seg` / `n - 2 - t` in TrainInspector.tsx (two), TrainStops.tsx, networkTips.ts, stationLife.ts, and planOf's
  `lastStretch - q.stretch` (and its clamp of -1 to 0).
- The four `[...stops].reverse()` run-1 lists (TrainInspector, TrainStops, OneRider twice) and networkTips'
  `l.stops[0]` terminus for run 1. stationLife's mirrored index stays, for lines without `backRun`.
- `paired` in lineRuns.ts and its two imports here.

## What the player will see
On an exact-stops line whose way back stops at a different number of stations, trains on the way back fill up on the
map with their riders on every stretch, the train panel shows their riders, the right next stop and terminus, the stops
ahead with who gets off, and a sample rider; station faces and sounds play at the way back's own stops. Every other line
is exactly as before.

## Not asked for
- On a stretch the way back skips through, its line stroke takes the run-0 stretch the train enters first, so in the
  Traffic view its width can differ from the way-out stroke beside it (already off today, under the old count-back).
  Match the stroke to the stretch it lies on instead?

## Edit time and derived state
- **Edit time ok.** planOf's run-1 map is one O(n0 + n1) pass per line, and planOf already runs only for lines not kept.
  Panel and tip reads are one line's; stationLife's scan is the visible lines only.
- **Derived state: none.** `l.backRun` arrives in the same clock row as `l.stops`; a change to it makes a new row, which
  `lineKept` already treats as changed.

## Production files
- `trainworld/app/src/game/lineRuns.ts#run0Stretch#paired`
- `trainworld/app/src/game/lineRuns.test.ts#*`
- `trainworld/app/src/map/networkLines.ts#buildLines`
- `trainworld/app/src/ui/inspector/TrainInspector.tsx#TrainInspector#OnBoard`
- `trainworld/app/src/ui/inspector/TrainStops.tsx#runCarry#alightShares#TrainStops`
- `trainworld/app/src/ui/inspector/OneRider.tsx#OneRider`
- `trainworld/app/src/map/networkTips.ts#trainTip#crowdLines`
- `trainworld/app/src/map/stationLife.ts#startStationLife`
- `trainworld/app/src/game/boarding.ts#tripLoad`
- `trainworld/DECISIONS.md` (map)
- No sim file. Meets T-6956 at lineRuns.ts (lands after it); meets T-6957 at game/boarding.ts (`tripLoad` only, after
  T-6957 has landed its `packRiders`/`packArrivals` there).

## Tests, done command, fixture
- **lineRuns.test.ts** gains: `run0Stretch` on the `express` line (out A-E, back E, D, B, A) gives 3, 2, 0 for back
  stretches 0, 1, 2; -1 for a way-back stretch between stops run 0 doesn't make; and `n - 2 - j` for every j of a
  mirrored four-stop line.
- **One game run** (`checks/play.mjs`, own Vite), T-6879's fixture in a fresh Berlin game: a rail line of 5 or more
  stops laid the player's way, exact stops, one intermediate stop dropped on the way back only, run to a busy period.
  Select a way-back train past the dropped stop: its riders above 0, its next stop the way back's own. Before (master
  with T-6957): 0 or a wrong stop. If the shape doesn't reproduce in 2 runs, stop and report the shape needed.
- Done command (Astra; all allowed): `npm run check --prefix trainworld/app`;
  `npm run test:ts --prefix trainworld/app src/game/lineRuns.test.ts`; `node trainworld/checks/gates.mjs --change fix`.
- Budget: App logic (typecheck + 1 game run; no benchmarks).

## Order and estimate
- After T-6957 (the fill, `line_carry` and `alight_shares` it ports, and its boarding.ts edits) and after T-6956
  (`run0Cover`, `runStops`). It can't build beside either.
- T-6879 (Astra, +264/-188) ran 63 min launch to landing; this is about +110/-55 over nine app files: **about 45-55 min,
  Astra.**

VERDICT: simplest
