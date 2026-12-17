# T-6769 plan: an added track rejoins normal spacing past a side platform

**Call made mid-build, 12-17 01:26 (orchestrator, to t6769):** Review findings: artifacts/trainworld/gemini/t6769-review.md (3 findings). Finding 1 is settled by the mid-build call at the top of notes/T-6769-plan.md on master: the beside walk stops at tracks that were not added, so the bend closes before the joint and the joined existing track stays put. Fix all three, then run agent_cargo.py test --full and report. General rule for the test run (trainworld/CLAUDE.md 'A failing test'): fix your own code and carry on; ask before changing any test's expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-17 01:34 (orchestrator, to t6769):** FYI: t6779 makes a small change to the end_ops caller inside world/ops.rs apply_spread_updates. You keep that function; you land first and t6779 rebases after. Nothing to change on your side.

**Call made mid-build, 12-17 01:39 (orchestrator, answering t6769's question 1):** Yes to all three. t5240/t5229: read track_off_at at the platform and keep every expected value (the clearance at the platform is what a player sees), keep the island base check, add the base checks for the new pitch. t6672: radius 29 is right; the 32 m case now succeeds because added track keeps normal 6 m spacing, which is this task's intended change; the test keeps its meaning (a curve too tight for an added track). Note both in notes/T-6769.md and your report, then finish the full suite. Question: "T-6769 full suite 3 failures. t5240_add_track_beside_station_clears_platform_without_shifting and t5229_add_platform_on_third_track expect +/-1200 cm in slot_off_m, now +/-600 stored. I propose keeping every expected value, reading track_off_at at the platform for the side cases, keeping the island base check and adding base checks for the new pitch. t6672_passing_refused_where_add_a_track_is_tight expects AddTrack:Tight but now succeeds at radius 32 because 32 - 6 >= 25. I propose radius 29 in that fixture so 29 - 2 >= 25 and 29 - 6 < 25, keeping all assertions. OK to adapt these tests this w"

**Mid-build call (orchestrator 1, 12-17 01:55), review finding 1 (artifacts/trainworld/gemini/t6769-review.md):** the
beside walk stops at tracks that were not added, so the added track's bend closes before the joint (Room::Squeeze) and the
joined existing track does not move (track rules precedence: existing rails staying put beats looks). No push on an added
track may be left unclamped at a joint; if the bend cannot close in the room left, say so in the report rather than move
the existing track.

**Mid-build call (orchestrator 23, 12-16 23:40):** the platform width ("Part 2", change 5, its stationWidth test, the
ui-map.md sentence and the screenshot of equal strips) is T-6770's (notes/T-6770-plan.md), not this task's. This task
builds changes 1-4 and 6 only; the app files are out of its Production files.

Written against master b68a94fb6. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/` or
`app/` (= `trainworld/app/src/`). Nothing here was run. Her words and the two cases: notes/T-6769.md. Cause of the 10 m:
notes/addtrack-side-platform-2026-12-16.md.

## Simplest model and invariant
**Invariant: the room between a side platform and the next track out is a push in that platform's station's spread,
worked out by the station's spread solver, whichever was laid first. A track's own stored spacing never holds platform room.**

- Today the two orders store it in two places. Platform beside track: the solver (`lanes.rs` `deficit`, 4 + 6 m where a
  face looks at the gap) gives the next track a `Push` over the platform's span with an S each end (her bottom case).
  Track beside platform: `beside` writes 10 m into the new track's own offset (`TrackRec.off`) for the whole piece, and
  `carry_platform_strip` copies it onto pieces under 80 m (her top case). Two owners, two shapes.
- New: Add a track lays the new track at its neighbour's spacing everywhere (R90 without its clause). In the same edit,
  each faced station with a platform on a piece that gained a track works out, with its own solver, only the extra
  room the new tracks need, and stores that as pushes on the new tracks (`Room::Squeeze`: never refuses). Placed tracks'
  pushes stay byte for byte. Store once: the room belongs to the station, so removing the station takes the bend away
  (as in her bottom case), and the next platform edit re-solves it the same way.
- **The extra push is on top of the neighbour's copied push** (`pushes_for_tracks` in `apply_raw`, unchanged). Its d is
  the solver's shift of the new lane minus that of its nearest kept lane, the same difference `spread_delta`'s added
  mode takes today. Copy plus an outward push is never closer to the neighbour than the copy alone, so the new rail
  can't meet it anywhere.

**Why nothing simpler works.** Keeping the 10 m on the track but only near the platform (the diag note's option C)
is a second owner: the bend outlives a removed station, and crossing joints re-does the spread walk. Re-solving the
whole station on an add moved placed rails in 17 of 90 adds (T-6554, against R3). Storing the solver's total push in
place of copy plus extra lets its S return sooner than the neighbour's and meet it (T-6554's reason). Refusing: she said no.

**Rows: 0 added, 0 removed, 2 reworded (R90, R16).**
- R90 old: "Adding a track takes its neighbour's drawn shape and spacing (10 m or more beside an outward platform); its ends join free ends they line up with, taking their way."
- R90 new: "Adding a track takes its neighbour's drawn shape and spacing; its ends join free ends they line up with, taking their way."
- R16 old: "Choosing island, side or one-side platforms shifts the station's own tracks to make room along the whole platform."
- R16 new (her words, 12-16 ~23:2x, approved): "Platforms can move out tracks beside them so that they don't overlap."
- R90 new approved (her 12-16 ~23:1x "r90: yup").
- R89 is unchanged and now holds for this case too: the new track changes spacing past the platform's end, not beside it.

**Part 2, the narrow inner platform.** Set in `app/map/stationGeometry.ts` `spanForRun`. A box side with another track
of the piece beyond it is "closed": its rim is 4 m (`SPAN_RIM_M`), cut to half the gap (T-5191, meant to keep a
bare middle track out of a split box), and the shader (`boxSidePx`, `BOX_HW_GLSL`) gives only open sides the full
reach. A side platform facing the other track counts as closed, so its strip is about 4 m against about 6 m outside.
**Rule: a run's side whose edge track has a platform facing that way is open**, whatever lies beyond (her "platform is
allowed to overlap platform"). Bare sides keep T-5191's clamp. `docs/ui-map.md`'s box paragraph changes to match.

## Changes
1. **net/spread/lanes.rs.** New `beside_delta(ls, added)`: kept lanes get shift 0, each added lane gets its shift minus
   its nearest kept lane's; false when all are 0. The nearest-kept-lane lookup becomes one helper that `spread_delta` uses too.
2. **net/spread.rs.** `SpreadAsk` gets `beside: Option<&[(u32, u8)]>`. `spread_groups` calls `beside_delta` when set
   (skipping a group it returns false for) in place of `spread_delta`. New `Network::added_track_pushes(n, added)`:
   `compute_station_spread` with that ask and `Room::Squeeze`; returns (cluster, pushes on added tracks only).
3. **world/ops.rs `apply_spread_updates`.** When `plan.added` is not empty: the stations (by `spread_node`, once each)
   with a platform on a piece in `plan.added` (`platforms_on`) or at its end node, faced, and not in `laid` or `followed`.
   For each, `added_track_pushes`; where not empty, `Op::Spread { node: owner, pushes: stored(owner) ++ new }` with
   `owner = stored_spread_group(sn).0` (not the fresh cluster's first node: `station_spread` reads a member's own list
   first, so a write there would hide the owner's), through the existing `apply_batch`. This set joins the early-return
   test. Forward edits and trials only (undo and redo replay `Op::Spread`).
3b. **One track can now hold two pushes of one station (the copy and the extra), so every reader sums them.** New
   helper `pushed_d(pushes, piece, key, [lo, hi])` in net/spread.rs: the sum of d over that track's pushes overlapping
   the window. `spread_delta`'s stored-push lookup (lanes.rs, `find` on piece, key and window) and
   `station_track_shift` (spread.rs, `find` on piece and key, the whole piece as window) both call it.
   `pushes_price` counts each (piece, key) once, over the union of its pushes' extents, before its per-piece sum.
4. **net/beside.rs, addtrack.rs, wasm/rebuild.rs:** the Deletes below. Only `Laying::Station` (passing tracks, R101)
   still widens and carries. `widen` returns the tracks only; `edge_ops_strip` folds back into `edge_ops`.
5. **app/map/stationGeometry.ts `spanForRun`:** a new `faced` mask (1: slot a's platform faces the low-slot side, 2:
   slot b's faces the high side) opens that side. `platformSpans` works each run's mask out of the node's face pairs
   (bits as `buildStations`' `emitRun` reads them); `anchorSpans`, `stationSpans` pass them through; callers pass the
   node's `faces` (`buildStations` twice, `buildMovePlanDraw`, `drawnBox`, `placedBox`), and `pickSpans` its per-slot
   faces. `oneBox` passes 0 (unchanged; see "Not asked for").
6. **Docs.** track-rules.md R90 and R16 (text above; Code: R90 drops `carry_platform_strip`, R16 adds
   `added_track_pushes`, `beside_delta`, `apply_spread_updates`; Check: the new tests). track-and-service.md, Add a
   track: its "(at least `TRACK_PITCH_M + PLATFORM_STRIP_M` ... T-5240 / T-6554)" becomes "beside a platform, the
   station's spread bends it clear along the platform". ui-map.md: "A platform side with no track of the piece beyond
   it" adds "or whose platform faces that way".

## Readers, from a search (one owner each)
- net/beside.rs owns: `beside` (addtrack.rs:97, wasm/rebuild.rs:866), `needs_platform_strip` (beside.rs:120, :128),
  `carry_platform_strip` (addtrack.rs:104, wasm/rebuild.rs:1135). `Laying::Segment`: wasm/crossings.rs:221
  (`segment_ops`), :363 (`drawn_added_track`, never at platforms: :250, :314), rebuild.rs:866, :1135, beside.rs:100, :164.
- `spread_delta` and `SpreadAsk.added` (net/spread/lanes.rs; net/spread.rs): spread.rs:1055, :1168; world/ops.rs:299-310.
- `SpreadPlan.added` (world/ops.rs `plan_spread_edits`): ops.rs:221-226 (held relays), :302 (followed), :1107 (walk).
- The room number (`deficit` in lanes.rs, `PLATFORM_STRIP_M` params.rs:66): lanes.rs:82, :145; beside.rs:113, :170 (Station only after).
- Two pushes on one track (owner: the station's stored list; Neon's check, item 5, confirmed on master). Sum already:
  drawn.rs:127-137 `push_excluding`, lanes.rs:84 `strips_clear`; copy all: beside.rs:30 `pushes_for_tracks`; `any`
  only: spread.rs:876. **Take the first, so change (3b):** lanes.rs:202 `spread_delta` (a later station edit would see
  only the copy, fail its deficit test and fall back to a fresh solve that can move placed rails), spread.rs:1027
  `station_track_shift` (read by parting.rs:105 `seam_choice`). **Counts twice, so change (3b):** spread.rs:1898-1924
  `pushes_price` (adds every push's length; preview and charge both overpay at 4- and 6-track side stations).
- Stored owner: `station_spread` spread.rs:544-556 returns a member's own list if not empty, else the owner's
  (`stored_spread_group`); `cluster_spread_ops` ops.rs:174 writes the leader and clears the rest. Change 3 writes the owner.
- `spanForRun` (app/map/stationGeometry.ts): stationGeometry.ts:365, :370; stationTool.ts:515, :520, :528; trackStrokes.ts:707.
- `platformSpans` / `anchorSpans` / `stationSpans`: trackStrokes.ts:530, :543; networkStations.ts:458, :727;
  movePlan.ts:314; stationAhead.ts:65; stationTool.ts:730; stationFree.ts:116 (a new station, no faces: unchanged).
- `PlatformSpan.open`: stationGeometry.ts:321 `mirrorSpan`, :711 `spanFlags` (read by `boxSidePx` :520-528 and
  `BOX_HW_GLSL` :718-727), networkStations.ts:462 `sameSpans`.

## Deletes
- `beside`'s Segment widening; `needs_platform_strip`'s `unfaced_strip` argument and node-station loop;
  `carry_platform_strip`'s `laying` argument and `EASE_M` short-piece rule.
- wasm/rebuild.rs `edge_ops_strip`, `widen`'s strip flags, `groups`' `strips` map and carry call.
- Test `t6554_panel_short_piece_keeps_ten_m_spacing` (pins the deleted carry; its case moves to the new joint test).

## What the player will see
Adding a track beside a side platform station lays it at the normal spacing, bending out clear of the platform only
alongside it and back to normal spacing past it, the same shape as placing the station on tracks already there. Nothing is refused for it.
Removing that station later straightens the added track, as it does for the bottom case today. The same happens for
the track panel's count change and for doubling a single track beside a one-side platform (today that runs through the platform).
Side platforms facing another track are drawn full width, the same as the outer ones, at every station, the ghost included.
Changelog (track, fix): "a track added beside a side platform now bends clear of it only alongside the platform";
"side platforms facing another track are no longer drawn narrower". No new in-game text.

## Not asked for
- One-platform stations facing another track are also cut to half the gap (5 m of a 10 m gap, against 6.8 m). Widen those the same way?

**Saves:** no format change. Tracks added since T-6554 (12-14) keep their stored 10 m until deleted and added again.
Beside a legacy station with no laid faces an added track gets normal spacing, as placing such a station does.

## Edit time and derived state
- **Edit time ok.** Only an edit adding tracks on a piece with a platform runs one solve per such station (the solver
  every platform edit runs, local walks; `Room::Squeeze` skips `spread_clear` and `spread_all`): 1-4 per Add a track
  plan or preview, one per trial. No whole-world scan, no cache skipped.
- **Derived state: none.** The extra push is stored once in the edit; undo puts back the old list (`Op::Spread`'s inverse).

## Tests (wasm/spread_tests.rs; fixture: `t6554_add_first_row_side_platform_keeps_old_rails`, `route`, `place`)
- `t6769_both_orders_give_the_same_gap` (the invariant): (a) a double, a side station, Add a track below; (b) a triple,
  the same station on the top two (`place` with left +2). The third track's gap to its neighbour, every 10 m from 400 m
  before to 400 m past the platform, matches within 5 cm; 10 m alongside the platform, 4 m at both ends; placed rails
  kept (`assert_rails_kept`); preview price equals the charge; undo and redo to the byte; both sides.
- `t6769_added_track_bends_back_across_joints`: from `t6554_short_piece_keeps_ten_m_spacing`'s three pieces: 10 m
  alongside, never under 4 m, back to 4 m on the far piece, one track through both joints.
- `t6769_station_edits_keep_or_take_the_room`, on 2, 4 and 6 tracks (4 and 6: the neighbour already has a push, so the
  new track holds two): after the add, lengthening 20 m keeps every track's push at the platform middle (as
  `t6554_platform_edit_after_add_or_middle_delete` checks) and the new track 10 m off alongside; preview equals charge,
  and `pushes_price` of a copy plus an extra on one track equals that of the longer one alone; removing the station
  leaves the new track 4 m off all along.
- **Expected to change on purpose** (report each, old and new line): `t6554_platform_edit_after_add_or_middle_delete`
  part 1 (new track's push is its neighbour's plus the 6 m); `t6554_wide_spaced_track_keeps_pitch_and_clears_platform`
  (stored +900 cm, gap at least 10 m alongside); `t6554_short_piece_keeps_ten_m_spacing` (replaced by the joint test);
  offset_tests.rs `t6571_add_track_beside_side_platform_bends_past_joint` (the bend past the joint is the station's
  push on e2, not an ease record). Everything else (edit_table_tests.rs `overlap`, the t6491/t6612 add tests,
  passing tracks, R101) passes unchanged.
- **App:** app/map/stationWidth.test.ts: offsets [4, 0, -4], slots [0, 1], slot 1 facing slot 2: the span is open on
  that side and both `boxSidePx` sides are equal; a bare side still stops at half the gap.
- **Stop rule:** if `t6769_both_orders_give_the_same_gap` differs by more than 5 cm, stop and report both gap
  profiles. Any other failing test that states another rule: stop and report it.

## Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `npm run test:ts --prefix trainworld/app src/map/stationWidth.test.ts`;
`npm run check --prefix trainworld/app`; `agent_cargo.py wasm`, then one game run and one screenshot on her top case
(a double side station, a track added below, zoom 17: both platform strips the same width, the new track back to 4 m
past the box); `node trainworld/checks/gates.mjs --change fix`. Budget: "Trip figures, sim" (routes don't move; the NYC figure diff can be skipped).

## Production files
```
trainworld/sim/src/track/net/spread/lanes.rs#spread_delta#beside_delta
trainworld/sim/src/track/net/spread.rs#SpreadAsk#spread_groups#added_track_pushes#pushed_d#station_track_shift#pushes_price
trainworld/sim/src/track/world/ops.rs#apply_spread_updates
trainworld/sim/src/track/net/beside.rs#beside#needs_platform_strip#carry_platform_strip
trainworld/sim/src/track/addtrack.rs#add_tracks_on
trainworld/sim/src/track/wasm/rebuild.rs#edge_ops#edge_ops_strip#widen#groups
trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md
```
Tests: wasm/spread_tests.rs, wasm/offset_tests.rs. Launch after T-6705 lands (track-rules.md).

## Estimate and builder
Astra (gpt-6.3-astra). About **95 min**: sim changes 1-4 about 40 (3b about 10), app change 5 about 15, tests and repins 25, full
suite and the game run 15. Similar runs: T-6491 44 min over 2 runs (+161/-55), T-6762 62 min over 2 (+123/-52).
About +170/-110 lines. That is just over one run, so split by landing: T-6769 keeps changes 1-4 and 6 (about 70 min);
the platform width (change 5, its stationWidth test, the ui-map.md sentence, the screenshot) is its own task, about
25 min, Sonnet or Astra, independent of the rest and able to land first.

VERDICT: simplest
