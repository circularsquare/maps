# T-6207 plan: a lit platform's number comes from the sim

**Mid-build call (orchestrator 20, 12-11 21:40), review finding 2 (PLAN CHANGE offered):** no guess carries a number
across a platform click. A circle newly lit by a click stays blank until the sim answers (a few hundred ms on a big
save); no fallback is added. "What the player will see" gains that one moment.

Written against master b785511b9 (T-6205 landed as 119cb3b5e), read only; nothing here was run. Paths are under
`trainworld/sim/src/track/` unless they start with `app/`. Her save: `artifacts/trainworld/scratch/exactstops/fetched/
trainsworld-helsinki-day-113.save`, line 45, station 863. Rule row: R71 (extended, no new number).

## Invariant
- **I-L:** on an exact line, every platform row `line_platforms` lights carries the numbers of exactly the stored stops
  that light it, and every one of those stops has a number in the exact list. So no lit circle is drawn without a number.
- **Owners:** which stops light a platform: `plat_pin` (wasm/platforms.rs), the one loop that already decides `on`.
  Which number a stored stop `(run, runIdx)` gets: `exactRows` (app/src/game/exactRows.ts), which already decides the rows.
  The app joins the two on `(run, runIdx)`; it no longer matches a number to a circle by side and place.

## Simplest model, and why not simpler
- **Emit the lighting relation once.** `plat_pin` already walks every stop for every platform row to set `on` and `pin`.
  It also hands back the `(run, runIdx)` of each stop it matched, and a new `TrackApi::line_platform_visits(line)` returns
  them as rows `[node, side, place, run, run_idx]`, one per (lit row, stop lighting it), with the row's own emitted
  `place` (column 4 of `line_platforms`), so the app's circle key `${id}/${side}/${place}` matches by construction.
- **`exactRows` says which stored stops each row stands for:** its own `(run, runIdx)`; on a closed run, the closing copy
  it drops (goes to that run's first row, the departing copy's); a shared-terminus row merged into the row before it; and
  the last row popped onto the first. Every stored stop then has exactly one number.
- Why the two cases fail today, and why the join fixes both:
  - **Path D (her line 45):** `without_leave_copies` lights the ring's closing copy (side 0, place 1 at 863); `exactRows`
    keeps the departing copy's row, which `pin_with_twin` blanked to side 2, no place. `buildVisitLabels` looks for a
    side-2 circle, finds none, and the lit circle stays blank. With the join, the circle's stop is `(0, last)`, which
    `exactRows` folds into row 1: it shows "1".
  - **Path C (unrouted exact line, Auto stop with no side yet):** `matches_plat` lets a side-2 stop light the first
    platform each way; the app matches it to no circle. With the join, both lit circles carry its number.
- **Not simpler:** copying `matches_plat` (with its `first_place` rule) and the leave-copy rule into the app is the
  third copy this task exists to remove. Re-deriving the pairs from `line_platforms` rows (matching each lit row against
  `line_visits`) also fails: the single-row branch of `station_platforms` lights with `NO_PLACE` but emits the row's real
  place when a side has one place, so a re-match on that place misses stops with another stored place. The pairs must
  come out of the same `plat_pin` call. A column on `line_platforms` was the T-6205 sketch; a platform can be lit by any
  number of stops, so it would need variable rows, and `line_platforms` has about 40 test readers of its stride 7 (below).
  A sibling call keeps the stride.
- **Stale pairs:** the pairs and the rows they map through must come from one world. Today `place()` mixes `this.visits`
  (the newest world) with `this.plats` (the last answer). So the numbers are worked out once, in `askPlats`' answer, from
  that answer's world `w` (its `lineStats[line].visits` and flip), and stored on each `Plat`; `place()` only reads them.

## Changes
- **wasm/platforms.rs**
  - `lights(net, run, i, balloon, s, side, place, first)`: `!leave_copy(run, i, balloon) && matches_plat(..)`, the one
    per-stop test. Readers: `plat_pin`, and `plan_click`'s click-off loop (same test today, written inline).
  - `plat_pin`: takes `made(&d)` and `balloon` (true indices) instead of the filtered `Runs`; skips leave copies through
    `lights`; optionally pushes each matched `(run, i)` into a caller's list (no allocation when not asked).
  - `station_platforms`: takes `made(&d)` and an optional pairs sink; for each row it emits with `on`, it pushes one pair
    per stop from the same `plat_pin` call that set `on`. In the third branch (`line_plats`, unreachable for exact lines
    since `side_places` is empty unless `by_track`), a lit place takes the side-wide call's stops.
  - `line_platforms`, `platform_reach`: pass `made(&d)`, no sink.
  - New `line_platform_visits(line)`: empty unless exact rail; walks the distinct nodes of `made(&d)` (not every node)
    through `station_platforms` with the sink. Stride const `PLAT_VISIT_STRIDE` = 5 beside `REACH_STRIDE`.
- **app/src/game/exactRows.ts**
  - `Visit` gains the list of stored stops `(run, runIdx)` it numbers, filled at the three places `exactRows` drops or
    merges a row (closing copy, shared-terminus merge, final pop).
  - New pure `platNumbers(rows, pairs)`: for each pair key, the 1-based numbers of the rows holding its stop, ascending,
    deduplicated, joined ", ". A pair whose stop no row holds is a bug: no fallback.
- **app/src/map/stopMarkers.ts**
  - `askPlats`: a third query `linePlatformVisits` beside `linePlatformUsers` (exact lines only; sent in the same
    `Promise.all`, so the worker answers them back to back on one world); on the answer, `platNumbers` over
    `exactRows(w's visits, w's flip)` and the pairs, stored on each `Plat` by `platsFrom`.
  - `place()`: a lit circle's label is its `Plat`'s numbers; `buildVisitLabels` is called for the station labels only.
- **app/src/map/stopCircleLayout.ts:** `CirclePlat` gets an optional numbers field; `buildVisitLabels` keeps its station
  map and loses the plat map and its parameters `platsByStation`, `isPlatOn`.
- **app/src/workers:** `protocolEdits.ts` query union, `clockQueries.ts` handler, `clockClient.ts` `STOP_READS`: add
  `linePlatformVisits`, as `linePlatformUsers` is.
- **Docs:** docs/track-rules.md R71: append "and every platform circle lit for the line shows the numbers of the stops
  that light it"; Code column adds `wasm/platforms.rs` `plat_pin`, `line_platform_visits`, exactRows.ts `platNumbers`;
  Check adds the two tests below. docs/ui-building.md, the exact circles sentence ("chosen circles show their visit
  number(s)..."): numbers come from the stops that light the circle; a stop with no side yet numbers the first platform
  each way.

## Readers (grep, master b785511b9)
| Thing | Readers | Owner |
|---|---|---|
| `plat_pin` | platforms.rs:1163, :1168, :1189 | platforms.rs |
| `without_leave_copies` | platforms.rs:228, :247 (deleted) | - |
| `station_platforms` | platforms.rs:232, :249, new `line_platform_visits` | platforms.rs |
| `leave_copy` + `matches_plat` inline | platforms.rs:173 (`move_target`, not a lighting test: left), :425 (`pin_with_twin`: left), :877 (`plan_click` off loop: to `lights`) | platforms.rs `lights` |
| `line_platforms` output (unchanged stride 7) | her_cases_tests.rs:29, :45; runs_tests.rs:112, :558; save/tests.rs:1921; exact_tests.rs:291, :379, :1665, :1694, :2182, :2330, :2393, :2601, :2688, :2722, :2779, :2916, :3319; oneleg_tests.rs:958, :990; plats_tests.rs:303, :376, :461, :617, :788, :875; app clockQueries.ts:23; checks/t5419-tallinn-invariants.mjs:89 | platforms.rs |
| `Visit` (new field) | ExactStops.tsx:30, :52, :80, :92; stopMarkers.ts:728; stopCircleLayout.ts:5; exactRows.ts:77 (`displayedStopCount`); exactRows.test.ts | exactRows.ts |
| `buildVisitLabels` | stopMarkers.ts:727 | stopCircleLayout.ts |
| `platPin` (app) | exactRows.test.ts:36-43 only (deleted) | - |
| `linePlatforms`/`linePlatformUsers` query | stopMarkers.ts:432-433; clockClient.ts:89; clockQueries.ts:23-24; protocolEdits.ts:581-582 | protocolEdits.ts |
| `this.plats` set/cleared | stopMarkers.ts:312, :337, :346, :436 (numbers ride on the Plat, so nothing new to clear) | stopMarkers.ts `askPlats` |

## Deletes
- platforms.rs `without_leave_copies` (its two readers pass `made(&d)`; `plat_pin` skips leave copies itself).
- The inline `!leave_copy(..) && matches_plat(..)` in `plan_click`'s off loop (now `lights`).
- stopCircleLayout.ts `buildVisitLabels`' plat map: the one-lit-circle shortcut and the three-step `find` (side and
  place, side only, side 2), and its `platsByStation`, `isPlatOn` parameters.
- exactRows.ts `platPin`, an app copy of the sim's `plat_pin` that nothing reads, and its test lines.
- plats_tests.rs `t6205_real_saves_invariant_every_lit_platform_has_visit` doc comment's "follow-up T-6213" pointer.

## What the player will see
While editing an exact line's stops, every lit platform circle now shows its stop's number. On her Helsinki line 45 the
ring's start station 863 had a lit circle with no number; it now shows 1. On an exact line not yet routed, a stop whose
platform side isn't set yet lights the first platform each way, and both circles now show its number (as before, a
circle two stops use shows both, "3, 9"). Nothing else changes: the list, counts and which circles are lit are as now.
No new strings. Changelog: one fix item, area stops/lines, `--fix`, "Every lit platform circle on an exact line shows
its stop number" (wording for the Neon pass).

## Edit time and derived state
- Edit time ok: `line_platform_visits` runs once per stop-tool refresh of the line being edited, over that line's own
  stations only, the same per-row work `line_platforms` already does for every node. No scan inside a loop over stops,
  pairs or lines; nothing per preview; no figures touched.
- Derived state: none new. The numbers on each `Plat` are worked out in the one assignment that sets `this.plats`, from
  the same answer's world, and replaced with it.

## Tests and done command
- **Her save (new, ignored, wasm/plats_tests.rs, `mend_tests::load_real` as the t6205 tests do):**
  `t6207_her_ring_start_circle_has_its_number`. Premise asserts on line 45: run 0 closed, its first copy at 863 with
  side 2 and no place, its closing copy at 863 side 0 place 1. Then `line_platform_visits(45)` has `(863, 0, 1, 0, last)`.
  Over every exact line of the day-113 save: each lit `line_platforms` row has at least one pair, each pair names a lit
  row and a `made` stop that is not a leave copy. Prints line 45's `line_visits` and pairs (`--nocapture`) for the TS case.
- **app/src/game/exactRows.test.ts:** for every existing fixture (line, flipped, one-stop, both rings), every stored
  `(run, runIdx)` sits in exactly one row. A case built from line 45's printed visits and pairs: `platNumbers` gives
  "1" for 863/0/1. A path C case: one run-0 stop with side 2 paired to two lit rows (side 0 and side 1 at one station)
  gives the same number on both.
- **One game run** ("App logic" budget): `play.mjs start` on her day-113 save in your tree's Vite, line 45 in Edit
  stops, zoomed to 863: screenshot of the numbered start circle to artifacts/trainworld/t6207/.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`;
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t620 -- --ignored --nocapture` (the t6205 and t6207
  real-save tests); `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; `npm run check --prefix trainworld/app`;
  `npm run test:ts --prefix trainworld/app -- src/game/exactRows.test.ts`; `node trainworld/checks/gates.mjs --change fix`.
- Stop rule: if line 45's premise asserts fail (the save no longer shows path D), stop and report what line 45 holds;
  if a pair names a stop no row holds, stop and report the line (that is a numbering gap, not a test to relax).
- Budget: "App logic" plus the Rust tests (no routing, service or figure change; no `--full`, no figure diff).

## Production files (for --files)
- trainworld/sim/src/track/wasm/platforms.rs#line_platforms#platform_reach#line_platform_visits#plat_pin#station_platforms#without_leave_copies#lights#plan_click
- trainworld/sim/src/track/wasm/plats_tests.rs#t6207_her_ring_start_circle_has_its_number#t6205_real_saves_invariant_every_lit_platform_has_visit
- trainworld/app/src/game/exactRows.ts#Visit#exactRows#platNumbers#platPin
- trainworld/app/src/game/exactRows.test.ts#*
- trainworld/app/src/map/stopMarkers.ts#askPlats#platsFrom#place
- trainworld/app/src/map/stopCircleLayout.ts#CirclePlat#buildVisitLabels
- trainworld/app/src/workers/protocolEdits.ts#ToClock
- trainworld/app/src/workers/clockQueries.ts#QUERY_HANDLERS
- trainworld/app/src/workers/clockClient.ts#STOP_READS
- trainworld/docs/track-rules.md, trainworld/docs/ui-building.md

Overlap: t6215 adds a track-rules.md row (docs only; R71 is a different row). t5900 edits clockClient.ts but never lands
on master. T-6200 (not launched) lists none of these files.

## Estimate and builder
About 170 lines added, 60 removed over 10 files: Rust about 50 plus a 40-line real-save test, app about 80. Similar:
T-6205 (Neon, +67/-62, 23 min in its last run, with two reruns before), T-6183 (51 min with a real-save test); the
"App logic" median is 18 min and "Trip figures, sim" 45 min (tools/agent_tokens.py stats). Add about 10 for the WASM
build and the game run on her save. **About 55-70 min, Gemini Neon** (track-rework).

VERDICT: simplest
edit time ok
derived state: none new
visible: her line 45's ring start circle and an unrouted line's side-less stops get their numbers
gaps: none; `move_target` and `pin_with_twin` keep their own leave-copy tests (they pick a stop to change, not lighting)
