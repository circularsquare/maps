# T-6269 next plan: what is left, the split, and the first landing

**Call made mid-build, 12-17 06:35 (orchestrator, to t6800):** Use --area performance for the changelog item (the plan's 'loading' isn't an area; your wording is fine: 'Big saves show their track and stations sooner when loading'). Then finish the post-edit checks the plan names (digests on NYC, Tokyo and Montana match master, typecheck, gates) and report with Fate: done or left. A failing test or digest: fix your own code; stop and ask only before you change an expected result, loosen a check or change a rule.

**Call made mid-build, 12-17 06:37 (orchestrator, answering t6800's question 1):** Carry on as you recommend: keep the result in your notes, finish held-saves, t4153, typecheck and gates, and report Fate: done with the timing numbers in the report. Two runs each with your own tree runs 475 ms apart can't separate a 173 ms delta from noise (other work held cores then); the held perf_bench at landing decides, and I won't land it if that shows the whole state build slower. Question: "T1 post-edit digests and preview gains pass both runs. NYC wall ms master 7328/7170 vs tree 7185/7660, tree mean 7423 exceeds master max 7328 by 95 ms and mean delta 173 exceeds spread 158. Tokyo passes. No extra measuring allowed. I recommend retaining this failed timing result, completing held-saves, t4153, typecheck and gates and using the planned held NYC bench for a decision. Should I do that or stop now under the plan stop rule?"

Written 12-17 against master 99d3fd92b (T-6786), read only: no build, bench or game run. Paths are under
`trainworld/app/src/` unless they start with `trainworld/` or `artifacts/`. Node times are the re-saved NYC save, packing
off, from notes/T-6269.md; browser figures are Node x 0.73 (T-6269-L3-plan.md) and marked guessed.

## 1. What is left, and who sees it
- **The bench now** (notes/T-6790-bench.md §1, 12-17, NYC 0.4 save, 2 held runs, head 33cf90e80): track and stations show at
  **8.6 s**, lines at **12.6 s**. v0.4.7.2 drew the whole map at **7.7 s** (T-6269-bench-resaved-2026-12-16.md run 3).
  Lines are +4.9 s (64%) behind; the P2 line (within 20%) is 9.2 s.
- **About 3.2 s of that is one-time conversion** of a 0.4 save (12-16: 14.9 s on the 0.4 save, 11.7 s re-saved). A player
  pays it once per old save. **Re-saved NYC has not been measured since 12-16**, before T-6761 (track first), T-6774,
  T-6784 (-2.5 s on the 0.4 save's map) and T-6785/T-6786. So the gap players meet on every load is unknown; it may be
  near 9.2 s already.
- **What fills the 4 s between track and lines** is the line layout: corridors 1.24 s (T-6751, ARCHIVE) and line slots
  1.71 s (T-6269.md "L6 before", 12-16), then strokes, samples, speeds and the post. Before the track: the rows (state 2.30 s
  after T-6738), of which the run tables are 0.88 s (`sSamples`) and the complexes 0.23 s (`cxOf`, part B).
- **The title's 2.3 s is the same code as T-6790's stop click**: `ribbonSlots`' pass (lap `n.lines.slots`). The 2.3 s is L2's
  12-13 figure; after bc4da4731 it is 1.71 s packing off and 2.20 s packing on (L6 before). **It is not dev-only**: packing
  off is the published game, so players pay about 1.7 s Node (about 1.25 s browser, guessed) of it on every NYC-sized load.
  Line packing (`PACK_LINES`, lineBands.ts:25: dev and port 8800 only) adds 0.49 s Node on top, so 8800 is a little slower
  than players. bc4da4731's per-stroke byte compare runs only on edits (a first build keeps nothing to compare); its
  `railMean` per sample runs only with packing. The edit itself is fine for players: production stop click 381 ms median
  against 387 on 12-06 (T-6790-bench §3).
- **Her 12-14 bar:** 1.6x (0.4 save) and 1.5x (re-saved, 12-16) on a NYC-sized save are not a 2x step that 10% of players
  hit, so nothing here is a regression a landing made; it is the open part of P2's "within 20%", which is hers either way.

## 2. Simplest model
**Invariant: on a load, nothing waits for work it does not read.** The track and stations read none of the run tables or
complexes, so they go out before them (T1). The line layout reads neither the run tables nor the model, so it can run on
a second worker while the clock reads them (T2-T4). Only the slot state comes back: it is already plain data compared by
value (`SlotState` ribbonSlots.ts:68-78, `sameStrokes` :91-93, `sameSlots` :190-191), so the clock holds it as if it had
worked it out, with no second copy to repair. The clock keeps building its own bands in the same window, because the
bands' state holds functions and compares pieces by object identity (lineBands.ts:76, :98, :107); that removes the
overlap design's "caches for the first edit" landing (notes/T-6269-overlap-design.md).

This hides work; it does not delete it. Why nothing simpler deletes it:
- *Store the layout with the save (or a per-slot cache):* layout rules changed three times in five days (bc4da4731,
  T-6774, T-6403), so a stored layout needs a code version and is re-derived after most updates. Each load now re-derives
  and so heals any drift an edit's patch left (the T-4153 and T-6077 checks exist because patches drifted); a stored one
  keeps a drift for good. Only slots are plain data, so corridors (1.24 s) would still run. Saves grow.
- *One slot value per ribbon stretch instead of per 25 m sample:* moves lines where a piece's tracks spread (T-6147 reads
  the middle per sample), so GOALS "Lines sit as close to their own tracks as they can" gets less true. Her call.
- *Draw lines before their slots:* her "lines jump apart" objection. *More exact cuts in slots:* T-6756 found 2.6% left.

## 3. Split (one landing each, in order)
**Gate (rides on T1's held bench, no task):** add `run artifacts/trainworld/perfbench/dist/v0.4.7.2 --label v0472 --saves nyc
--runs 2 --no-ledger` to T1's hold. If master's re-saved `map` is under 9.2 s, P2's NYC first map is met; T2-T4 buy about
0.6 s more toward "as fast as" and I would not start them. If it is 9.2-9.9 s, T2-T4 cross the line. Over 10 s, they don't
reach it either, and the next lever is the per-stretch look change, which goes to her first.

| | Title | Context | Goal | Estimate | Builder |
|---|---|---|---|---|---|
| T1 | A load shows track and stations before reading run tables | A load reads the run tables and complexes (1.1 s Node on NYC) before the track and stations, which read neither. | On NYC the track and stations show about 0.8 s sooner (guessed); lines unchanged. | 45-60 min. T-6738 (clockMain run tables, +76/-26) 33 min launch to land; T-6785 45 min | Astra |
| T2 | A load's line layout runs before the run tables, on copyable inputs | The helper of T4 needs the band rows and line plans, now made inside `buildLines`, before the run tables. | Nothing alone; its Node check says whether T4 can work (same digest on a copy, copy time). | 55-75 min. T-6751 53, T-6774 57, T-6784 63 | Astra |
| T3 | A load's first state can wait on another worker | `restart` builds the first state in one synchronous call, so nothing can await a helper. | Nothing alone; a load behaves as now, with edits and ticks held until the first state posts. | 60-90 min. T-6761 (a new load-time message and branch, +160/-67) 91 min | Astra |
| T4 | NYC's lines are laid out beside the run tables | The line layout (bands and slots, about 3 s Node) waits for the run tables and complexes, which it doesn't read. | NYC's lines show about 0.6 s sooner (guessed); edits as fast as now. | 80-90 min. T-6761 91 | Astra |

T4's risks, for its own plan: a second heap at the load peak (guessed 50-150 MB, judged first); slots asked on the
helper leave the clock's bands memo without those ribbons (ribbonSlots.ts:136-138), so the first edit's `changed` must not
depend on it (`?patch=check` and t4153-net check it); on 2 cores the helper competes with demand opening packs. No task
touches T-6790's suspect files except T2 (networkLines.ts#buildLines): land T-6790's fix first or rebase.
Seen on the way, for T-6260: `restart` sends demand's snapshot only after the whole first state (clockMain.ts `restart`),
so the load's trip calculation also waits on the line layout.

## 4. Plan for T1: a load shows track and stations before reading run tables

### Model and invariant
**In a build that runs in one go (no pieces: no network posted yet, so nothing can come between), the run tables and the
complexes are read right before the lines, their first reader, after the track and stations.** Same functions, same
inputs, same posted state. Builds in pieces (edits) keep today's order: other work can come between their pieces, so a
model read after a network yield could be ahead of the rows. One existing boolean decides it: `pieces = rowsCanGo()`
(clockMain.ts:926). Nothing simpler gives the track sooner: the preview needs edges and stations, which come after the
rows today.

### Changes
- **workers/clockMain.ts#buildStateSteps** (:686): `tables` is read only when `!rowsOnly && pieces`; otherwise the
  placeholder `{ samples: NO_SAMPLES, lineTable: NO_PHASES }` as for `rowsOnly`. A comment says the caller reads them late.
  `cs.timing.sSamples` moves with the read.
- **workers/clockMain.ts#stateSteps** (:926-993): `complexOf` becomes a `let`, read up front (:965) only when `pieces`. The
  network gets one object `ns = { ...s, render: r, complexOf, buildingLL }` for both `networkSteps` (:969) and the
  `?patch=check` rebuild (:990). When `!pieces` it passes `ahead = { wants: () => posted.read === undefined &&
  performance.now() - started >= BUSY_MS, post: postTrackAhead, late }`, where `late()` does `Object.assign(r,
  tablesForRuns(cs.api!, s.lines, r.meta))` and `ns.complexOf = timed("cxOf", complexOfNodes)`, timing the tables
  alone into `tablesMs`. The old `!posted.net && posted.read === undefined` (:969) goes: `!pieces` is `!posted.net` (:866).
  `s.ms` and `cs.timing.state` add `tablesMs`, `buffers` subtracts it; `cxOf` stays in `buffers`, where it is counted
  today (it runs after `t1`, :965), so both keep their meaning.
- **map/network.ts#networkStepsFrom** (:259-264): after the stations piece and its track post, `ahead?.late()` right after
  the `yield` (:261) and before `lapT = performance.now()` (:262), so its time is not charged to `n.lines.setup`.
  **`TrackAhead`** (:396) gains `late(): void`.
- **trainworld/docs/architecture.md** :144: one sentence: a first build reads the run tables and complexes after the stations.

### Readers, from a search
- `tablesForRuns`: clockMain.ts:686 (only caller). `complexOfNodes` (defined clockDemand.ts:904): clockMain.ts:965;
  clockPost.ts:66 (`postDiagram`, after `postState`); clockQueries.ts:59 (`lineRelated`, a page query). Neither of the last
  two runs inside a build in one go.
- Run tables on `r`: networkLines.ts:913, :915, :933, :938, :945, :1199, :1234, :1244, :1274, :1287 (all in `buildLines`);
  networkMarks.ts:482, :485 (`buildMarks`, after lines); network.ts:305, :367-369 (cache and post, last piece).
  Nothing in counts/splits, `buildEdges` or `buildStations` reads them (grep of networkEdges.ts and networkStations.ts).
- `s.complexOf`: networkStations.ts:779, :796-797 (`buildStationsRest`, after lines). `trackAheadOf` reads neither.
- `networkSteps`: clockMain.ts:969; network.ts:196 (`networkFromState`, no `ahead`: unchanged, as are
  checks/station-geometry.mjs:127, :133). `TrackAhead`/`ahead`: network.ts:204, :215, :260, :396.
- Timing: clockMain.ts:945, :991-993; tools/edit_bench.mjs:300 and clockClient.ts:1304 read `stateMs` of edits only.
- Globals set by the moved reads (`lineBends`, `backDrawn`, `pathsMoved` from `firstRun`/`drawnBack`) are read only in
  clockMain.ts and clockPost.ts:462-465, after the post.
- No open tree edits clockMain.ts#stateSteps or network.ts#networkStepsFrom (check `git status` and trees at launch).

### Deletes
- The second spelling of "first build" (`!posted.net && posted.read === undefined`, :969).
- For builds in one go: the run-tables read inside the rows and the complexes read before the network.
- No switch, tool or file goes. Step 0's scripts stay in the worker's scratch.

### What the player will see
On a big save the track and stations show sooner on load; the lines come when they do now; nothing drawn changes.
- Measured (Node): `sSamples` 0.88 s and `cxOf` 0.23 s on NYC. Guessed: about 0.8 s off NYC's `track` (8.6 s on the 0.4
  save), less on small saves. Small saves that now finish the stations under `BUSY_MS` get no preview (as designed).
- No new player text. One raw changelog item, area loading: "Big saves show their track and stations sooner when
  loading." (`--note "after T-6761"`); the orchestrator drops it if the held run shows under 0.5 s.

### Not asked for
- Should edits read the run tables late too? No: their pieces let other work come between (above).
- Should the rest of the rows (marks, full track, costs, phases, buildings) move too? Only if step 0's laps put them over
  0.2 s on NYC; then a follow-up.
- Does `track` count toward T-6269's goal, or only `map`? The orchestrator's call; this plan claims only `track`.

### Edit time
Edits build in pieces and keep their order and reads. No scan added, no cache skipped: `runTables` (clockMain.ts:537) and
the kept complexes (clockDemand.ts:326) are read the same way, only later.

### Derived state
None added; nothing outlives the build.

### Production files
- `trainworld/app/src/workers/clockMain.ts#buildStateSteps#stateSteps`
- `trainworld/app/src/map/network.ts#networkStepsFrom`
- `trainworld/docs/architecture.md` (one sentence at :144); `trainworld/notes/T-6269.md` ("T1": laps before and after)

### Done command and the measuring run
**Worker** (budget row: Loading, memory; no benchmark in the tree):
0. Before editing: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`. Copy
   `artifacts/trainworld/scratch/t6761/laps.mjs` to its scratch; point its second `run` at its own tree; print
   `cs.timing` `state`, `buffers`, `sSamples`, `cxOf`, `sMarks`, `sFull`, `sCosts`, `sPhases` and the trackAhead ms; make
   its `wants:` rewrite match the new expression. Run `node <scratch>/laps.mjs nyc tokyo montana` twice.
1. After: the same two runs. The script throws on any state digest that differs from master's: stop at the first. Stop
   rule: NYC's and Tokyo's trackAhead ms (mean of 2) fall by at least half of master's `sSamples` + `cxOf` in the same
   runs, and their state ms (laps.mjs's wall total from `sendState` to the posted state, laps.mjs:35, not
   `cs.timing.state`, which now holds `sSamples`) is not above master's spread.
2. `node trainworld/checks/held-saves.mjs` (the load path); `node trainworld/checks/t4153-net.mjs 2 12 nyc` (the
   `?patch=check` rebuild now reads the late complexes).
3. `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.

**Orchestrator, at landing** (bench builder, held): `powershell -NoProfile -ExecutionPolicy Bypass -File
trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs compare <master dist> <tree dist>
--saves nyc,nyc-resaved=artifacts/trainworld/scratch/bench6269c/resaved-nyc.save --runs 2"`, plus the Gate's v0472 run.
Judge bytes and memory first (unchanged expected), then `track`; `map` should not move beyond noise. If master converts
the 12-12 re-saved file on load, re-export it first as the 12-12 probe did (T-6269-diagnosis.md, the `export` message).

### Goals
None made less true: same drawing (digest), edits untouched, loading faster. P2 gets a little more true on `track`.

### Estimate and builder
Astra, 45-60 minutes: step 0 about 15, edits about 15 (about +25/-10 lines), checks about 20.

VERDICT: simplest. Two reads move behind a hook the first build already has, decided by a boolean it already has; nothing
stored, nothing drawn differently. Simpler for the whole of T-6269: run the Gate first, since it may show T2-T4 are not
worth their four hours.

## Question for Anita
On the re-saved New York save, the track shows at 9.4 s and the lines at 13.6 s. v0.4.7.2 shows everything at 9.0 s, and within 20% of that would be 10.8 s for the lines. Most of the 4.2 s in between is the game working out where each line sits beside the others. The biggest single piece is placing every line every 25 m along its track: about 1.7 s of worker time measured outside the browser, about 1.25 s in the browser (a guess).
The look change: work out a line's place once per stretch where the same lines share the same tracks, instead of every 25 m.
- What you'd see: track used by one line, or by lines that keep the same spacing all along, looks exactly the same.
- Where several tracks spread apart and close up again inside one stretch (express and local tracks widening around a station, or a trunk fanning out before a junction), lines no longer follow the spread. Each keeps one distance from the middle for the whole stretch, so a line can sit off its own track by up to about half the spread, then ease to its next place where a line joins or leaves.
- This is from reading the code, not tried. It makes this goal less true: "Lines sit as close to their own tracks as they can, spreading out only where they would overlap."
- Saving: roughly half of the 25 m placing, about 0.6 s off the 4.2 s (a guess).
Without the look change: the work just started shows the track and stations about 0.8 s sooner. Three more steps (about 4 hours of one agent) would show the lines about 0.6 s sooner, both guesses. So without it the lines arrive at about 13 s; with it too, about 12.4 s. Neither reaches 10.8 s.
Your choices:
1. Keep today's look and stop after the track-first step. The track counts as "the map loads" for this goal: about 8.6 s against 9.0 s. The lines follow about 4 s later.
2. Keep today's look and also do the three steps: about 0.6 s sooner lines for about 4 hours.
3. Also allow the look change: about 0.6 s more, still about 1.5 s over 10.8 s.
