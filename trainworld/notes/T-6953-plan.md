# T-6953 plan: the guard visits only trips near the view (left part)

Written 12-18 against master 4f5bbfa19, which holds the first part (4e50cb05b: `TrainGuard.draw` returns early when
time, trips, tables and view are all unchanged; its mid-build call and Neon FIX are in notes/T-6953-review.md).
Nothing here was run. Paths are under `trainworld/app/src/map/` unless they say otherwise. Revised 12-18 after
Neon's check (notes/T-6953-check.md, PASS WITH FIXES): its four gaps are folded in, and answered one by one at the end.

New title (orchestrator's yes): "Guard only the trips near the view". The old "Skip the train guard when the clock
is paused" can't hold: a paused pan must still guard newly visible trains, which is the review's FIX.

## The renderer.guardMs path, and what it scans per frame
`rendererDraw.ts` `trainsPass` -> `guardTrains` (times it into `rnd.guardMs`) -> `guardTrainsOn` -> `TrainGuard.draw`
-> `update` + `steady`. On every frame where the view or the time changed (a pan, or the clock running), three loops
run over **every trip in the buffer** (7,813 on her Asia save), wherever it is:
- `update`'s main loop: per trip, lag decay and the line's view box (per line, once); trips of guarded lines in view
  then get `profileS`, `trainFrameInto` and one projection, and become candidates.
- `clampHolds`: every trip, acting only on lag > 0.
- `steady`: every trip, `tripDrawn` plus history bookkeeping (`lastTau`, `shownAt`).
T-6946 item 5 measured those whole-buffer loops alone at 0.55-0.6 ms a frame on empty ground (no train in view).
The rest of the 1.6 ms on dense ground is candidate work on the lines in view.

## Simplest model and invariant
- **Invariant: a trip carrying no guard state is drawn on its own timetable, so the guard has nothing to do for it
  until its line is near the view.** Guard state is any of: lag not 0, `prevS` set, `singleWaitRes` set, `gapped`.
- So each frame the guard visits exactly: the trips of guarded lines whose box is within the 150 px margin (as
  today), plus the **active list**, the trips that carried guard state after the last visit. A visit to any other
  trip is a no-op today (decay of 0, NaN to NaN, -1 to -1), so skipping it changes no lag.
- The history (`lastTau`, `shownAt`) of a trip not visited last frame is not stored: it **is** its timetable at
  the last frame's time (it had lag 0 by the invariant). Drawn then iff `tripDrawn` at that time; `lastTau` = that
  frame's elapsed time. One private helper gives a trip's history either way, and **both** readers go through it:
  `steady` and `clampHolds` (which reads `lastTau` and `shownAt` before `steady` runs, for a trip just held near
  the end of its run). One rule replaces 7,813 writes a frame, and the lags come out the same as today, bit for bit.
- The one case not bit-exact: on the frame right after a service edit replaces the phase or meta tables, a skipped
  trip's "drawn last frame" is judged by the new tables, where today's stored flag came from the old ones. It matters
  only for a trip held that same frame whose drawn-or-not flipped with the edit; no step of the check edits.
- Visits run in ascending trip order (the visit list is sorted), so candidate order, and with it every tie-break in
  the holds, matches today.
- **Why nothing simpler works:** skipping when paused (the title) leaves panned-in trains unguarded (the review's
  FIX). A lag timestamp ("decay lazily") would leave `guard.lag` stale for off-view trips, and five places outside
  the guard read it (`tripLag` among them, which picks and tags use). Reusing `TrainIndex.query`'s visible list changes behaviour: it drops hidden lines, takes
  every train on a single-track line only if near the view, and falls back to "all" past 2,048 trips.
- Track rules: none touched (drawing only). Rows added 0, removed 0. docs/ui-map.md "Never through the train ahead"
  stays true as written ("for trains in or within 150 px of the view").

## Places that change
- **profiles.ts, new `tripsByLine(trips)`**: per line, its trip indices in ascending order (offsets plus indices),
  sized from the largest line in `trips` itself, with no line-count argument. Callers check `l < offsets.length - 1`.
  Built once per trips array (a WeakMap on the array). A line-count argument would differ between the two callers
  (`TrainIndex` counts lines to `backBase`, the guard counts every row, twice that with return rows) and rebuild the
  index twice a frame. One owner for the index `TrainIndex.syncTrips` builds today.
- **trainCull.ts `TrainIndex`**: `syncTrips` goes, with its `lineOff`, `lineTrips`, `trips` and `tripCount` fields
  and their resets in `syncNetwork`; `query` reads `tripsByLine`.
- **trainGuard.ts `TrainGuard`**
  - New private fields: the active list, a per-trip visit stamp (the frame number it was last visited, also the
    dedupe while building the list), the visit list (Int32Array scratch), and the game time of the last `steady`.
  - `update`: work out `seen` for every guarded line up front (today lazily, same box test); build the visit list
    from `tripsByLine` for guarded lines in view, plus the active list, deduped by stamp, then sorted ascending; the
    existing per-trip body runs over that list unchanged.
  - The clock-jump branch keeps its whole-buffer reset (rare), and adds three things: `gapped` cleared for every
    trip (today the whole-buffer loop clears it as lag hits 0; with selective visits nothing else would), the active
    list emptied, and the last-steady time cleared, so no history is derived across a jump.
  - The carried-lag loop (next trips of a held one) and `dropTrain` put the trips they write into the next active list,
    since they can touch trips outside the visit list.
  - `clampHolds` and `steady` loop over the visit list, and both read a trip's history through the one helper above.
  - At the end of `draw`, the next active list is the visited and written trips that still carry state.
  - `remap`: carries the stamp with the other per-trip arrays, and the active list becomes the trips it carried state
    over for. `clearLag` keeps the list (a superset is harmless).
- Builder's choice: the shape of the scratch arrays, and whether `carried.fill(0)` stays (a byte fill, about 1 us).

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| guardMs | rendererDraw.ts:988 (call), :1124-1127; renderer.ts:1392; checks/t1965-follow.mjs:137; checks/t3264-overlaps.mjs:226 | `guardTrains` |
| `guard.lag` (stays exact for every trip) | rendererDraw.ts:992, :1159; rendererTrains.ts:75, :78, :84 (`tripLag`) | `TrainGuard` |
| other guard reads | ui/inspector/Speedometer.tsx:58 (`lastTime`); main.ts:1051 (`steadyCounts`) | `TrainGuard` |
| line -> trips index | trainCull.ts:119-122 (fields), :180-181 (resets in `syncNetwork`), :184-203 (`syncTrips`), :269, :274, :282, :288 | moves to `profiles.ts#tripsByLine` |
| trip history (`lastTau`, `shownAt`) | trainGuard.ts:992-993 (`clampHolds`), :1010-1011 and :1042-1043 (`steady`), :656 and :670-671 (`remap`), :744-745 (clock jump) | `TrainGuard`, through the one history helper |
| whole-buffer loops | trainGuard.ts:765 (`update`), :982 (`clampHolds`), :1008 (`steady`); also :644 (`placeLines`), :662 and :694 (`remap`), which run only when the trips array changes | `TrainGuard` |

No open tree's branch touches trainGuard.ts, trainCull.ts, profiles.ts or rendererDraw.ts
(`git diff master...tw/<tree>`, all 8 trees; uncommitted edits in trees not checked).

## Deletes
- `TrainIndex.syncTrips`, its `lineOff`, `lineTrips`, `trips` and `tripCount` fields, and their resets in
  `syncNetwork` (trainCull.ts).
- `update`'s lazy per-line `seen === 2` path inside the trip loop (folded into the up-front line pass).

## What the player will see
Nothing different on screen: trains are held, released and drawn exactly as before. Panning or watching a big save
costs a little less each frame; on her Asia save, about 0.5 ms of the guard's 1.6 ms (estimate below). No new player
text and no changelog item (too small to feel).

## Not asked for
Nothing. (The single-track measuring follow-up the first version proposed is declined for now.)

## Edit time
No edit or preview work changes. `tripsByLine` is built once per trips array, which replaces the index `TrainIndex`
already builds then. Nothing adds a whole-world scan inside a loop over stops, pairs or lines.

## Derived state
Four pieces, all inside `TrainGuard` but the last. Rule for all: each may be a superset (an extra visit is a no-op);
none may miss a trip with guard state.
- **Active list** (trips that may carry guard state). Refreshed at the end of each `draw` that ran `update`: the visited
  trips that still carry state, plus any the carried-lag loop or `dropTrain` wrote. Replaced in `remap` by the trips it
  carried state over for. Emptied in the clock-jump branch (which resets every trip's state). Kept as is by `clearLag`
  and `setNetwork`, where a superset is harmless. The hold functions write only candidates, which are visited.
- **Per-trip visit stamp**. Written for each trip as it joins the visit list; the frame number goes up once per
  `update`. `remap` carries it into the new arrays with the other per-trip state (a trip new to the buffer starts
  unvisited). Never cleared otherwise: a stamp says only "visited at frame k".
- **Last steady time** (absolute game seconds, so an epoch change in `remap` leaves it valid). Set at the end of each
  `steady`. Cleared in the clock-jump branch, after which the helper reports "no history", as today's NaN fill does.
- **`tripsByLine` WeakMap** (profiles.ts), keyed on the trips `Float32Array` itself. Never refreshed in place: a new
  trips array (each trip sync posts one, `rendererTrains.ts` sets `rnd.trips`) gets a new entry on first use, and
  the old entry goes with the old array. This is the same identity rule `TrainGuard.draw` and `TrainIndex` already
  use for the trips array.

## Production files
- trainworld/app/src/map/trainGuard.ts#update#steady#clampHolds#remap#dropTrain#draw
- trainworld/app/src/map/profiles.ts#tripsByLine
- trainworld/app/src/map/trainCull.ts#syncTrips#syncNetwork#query
- No docs change.

## Done command and tests
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- **Equivalence check (one-off, the builder's scratch folder, never checks/):** through `checks/lib/play.mjs` on
  her Asia save `artifacts/trainworld/perfbench/saves/asianita-day633.save` (US packs are offline, so the NYC save
  can't load). It needs the trips, not final demand, so it doesn't wait for demand. Clock paused, game time set by the
  script (`tw.clock.set`) in 10 s steps, a fixed list of views: the probe's "dense" centre held still, a pan across
  it, a zoom past `CONFLICT_ZOOM` 14, a jump to empty ground (the probe's Kansas centre) and back. One rendered frame
  per step. Per step it prints a hash of `guard.lag`, `guardedCount`, `heldCount`, `steadyCounts` and `tripVersion`.
  It must show at least one step with held trains. The builder runs it on its own tree to show it works.
- **Landing run (the orchestrator's, a Sonnet builder with the core hold, as the 12-18 timings were):** master and
  the tree on two Vites in one `bench_hold.ps1 -Cores 4` run: the equivalence check on both, then
  `artifacts/trainworld/scratch/pan-after/probe.mjs` on asianita-day633.save, labels t6953-master and t6953-tree.
  - **Stop rule 1:** any step whose hash differs between master and the tree, outside a step where `tripVersion`
    changed on one side only: don't land; report the first such step (view, time, trips that differ).
  - **Stop rule 2:** dense-z11-paused or dense-z11-clock `guardMeanNonzero` not below master's in the same run:
    report both figures and don't claim the goal. Report far-z10's guard figure too (empty ground, which should fall
    to near 0).
- Fixture: none to copy; her Asia save and the probe's scenarios. No unit test (no fixture builds `NetworkBuffers` for
  the guard, and the equivalence check covers the claim).
- Budget: "App logic" (typecheck plus the one game run, the equivalence check) for the builder; the timing run is the
  orchestrator's.

## Goals
No goal made less true; no refusal or rollback added. Serves Performance 1 in spirit (per-frame cost stops growing
with trips outside the view).

## Estimate
- Similar: T-6953's first part, Astra, 22.1 min for +42/-16 (agent-tokens.jsonl, landings.jsonl 4e50cb05b);
  T-6949, Astra, +114/-62.
- This: about +120/-55 across three files plus the scratch check: **40-50 min, Astra** (app code, renderer). The
  extra 5 min over the first version is for loading the Asia save in the builder's one game run.
  Landing timing run: Asia load plus two probes and two equivalence runs, about 40-60 min wall, mostly waiting.
- Saving: about 0.5 ms of the 1.6 ms a frame on dense ground (about a third, from T-6946's 0.55-0.6 ms for the
  whole-buffer loops), near all of it on empty ground. The task's "about 1 ms" probably isn't reached on dense ground
  by this alone; the rest is candidate work on lines in view, not followed up for now.

## Neon's check, gap by gap
1. **NYC save offline:** right. The equivalence check runs on asianita-day633.save.
2. **`clampHolds` reads history before `steady`:** right (it reads `lastTau` and `shownAt` for a trip held near the
   end of its run). Both go through the one history helper.
3. **`tripsByLine(trips, lines)` would rebuild twice a frame:** right (`backBase` against all rows). It takes no line
   count and sizes from the trips.
4. **Clock jump must clear `gapped` and the active list:** right. Both are added to the clock-jump branch. The dead
   `trips` and `tripCount` fields of `TrainIndex` go with `syncTrips`.
Derived state: each piece and where it is refreshed or dropped is in "Derived state".

VERDICT: simplest
