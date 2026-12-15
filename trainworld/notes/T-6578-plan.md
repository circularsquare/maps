# T-6578 plan: platform changes keep the gaps you left (rework task C)

Read-only plan, 12-15, on master 3584e6e65 (T-6576 landing 1 in, ed8db028c) plus T-6577 landing 1 and T-6634 as
notes/T-6577-plan.md writes them (neither on master yet). Paths under `trainworld/sim/src/track/` unless they start
with `trainworld/`. Rework: artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md sections 1, 2, 3 (C).
Nothing was run. Neon check (T-6578-check.md item 5) folded 12-15. **One landing, Astra, about 95 min. Local**: no field of Network, Tracks/TrackRec, LineSvc or Cycle,
no router or cycle writer, no shared test helper (`SpreadAsk` and `SpreadPlan` are spread-local types).

## Model and invariant
**A station's own edit moves each of its tracks sideways by the change that edit makes to that track's push, never
more: the push stored for a track plus (the solve with the new platforms minus the solve with the old ones, both on the
track as it is now). A track the store doesn't push counts as stored 0. Curve lengths, speeds and flat spans are then
worked out from those pushes and the room around them at the act, as today.** One step does it, `spread_delta`, in
`spread_groups`: it rewrites each lane's shift (`LaneShifts::shift`) before `spread_group` walks it. Everything after
(walks, `room_out`, `Seams`, `first_even`, `fit_room`, `spread_clear`) is unchanged.
- Whole solve, as today, only where: the station has no stored push (placing it, or a curve lost in 0.5.0.2), an old
  platform's piece is gone (a followed anchor, a MovePlan), or the pinned shifts leave two lanes closer than the
  platform rule asks (`lane_shifts`' `deficit` above 0: a track under a platform).
- The neighbour refresh (T-6577 batch 2, `refresh_stored_spread_s`) is the same step with old = new platforms: every
  stored push is pinned, so only curve lengths move. That is T-6577's note ("spread_delta should be used in batch 2").
- **Deleting a station of a side-by-side group is the same step** (settled at the bottom, replacing "rewrites no push"): before = the group's platforms with the deleted one, new = without it, so the others' pushes lose only its contribution. If the deleted one held
  the group's list, the list passes unchanged to the next member (`cluster_spread_ops`). This is what already happens
  when the deleted one is not the holder; which one holds it is only node order. `old_partners` goes.
**Why nothing simpler works.** A whole solve reads only the track as it is now, so it can't tell a gap a player left
from room the station may close; the store is the only record of the shape. Storing per-platform contributions instead
(Fable's model) is a save level and a new record for what one subtraction gives. Copying stored pushes with no solve
would leave a lengthened platform's new part unpushed. Solving the delta per stored push (the rework's wording) breaks
where a lane spans several pieces or the store and solve disagree on lanes; per lane, inside the solve, has one owner.

## Changes
1. **net/spread.rs**
   - `SpreadAsk` gains `before: Option<&Before>`: the station group's stored pushes (as stored now) and its platforms
     before the edit (`SpreadPlatform` list, cluster-expanded as `compute_station_spread` expands it).
   - New `Network::spread_delta(ls, before)`: the old solve is `lane_shifts` on `before`'s platforms at the same lane
     set; per lane, shift = stored push on that lane's track whose flat part overlaps the platforms (sign in the lane's
     frame, as `spread_shifts_with_nodes` turns it; 0 if none) + new shift - old shift. Returns false (keep the whole
     solve) on the three conditions above. `spread_groups`' visitor calls it when `ask.before` is set.
   - `compute_station_spread` passes `before` through. `refresh_stored_spread_s` sets `before` to its own platforms now.
   - New `Network::planned_spread(n)`: the held plan as Construct will lay it, `before` = laid platforms now, new =
     planned. `station_spread_as(n, true)` and `held_price` use it (held_price: its active members, `widen` on new only).
   - `spread_delta`'s per-lane step (stored push + new shift - old shift, or false) is one function both callers use:
     `spread_groups`' visitor and `station_track_shift`. That one's held branch (`planned && station_planned(m)`,
     read by `seam_choice` in parting.rs during another station's walk) today returns the raw planned `lane_shifts`,
     which after a middle delete disagrees with `planned_spread(m)`; it takes the delta with `before` = m's laid
     platforms, the raw shift only where the step says whole solve. Not `planned_spread` itself: that walks, and a
     walk calling it from `seam_choice` can recurse between two held neighbours. The `!spreads_known` path stays.
2. **world/ops.rs**
   - The before-capture (T-6634's `plan_spread_edits`, B's `SpreadPlan::was`) also keeps the edited station's
     cluster-expanded `SpreadPlatform` list, laid and planned.
   - `apply_spread_updates` batch 1 (laid_validate and surviving nodes) passes it as `before`; batch 2 refreshes go
     through the pinned `refresh_stored_spread_s`. The held check's pv/pn solves and `find_planned_neighbors`' check
     call `planned_spread`, so check, quote and Construct read one function.
   - Deleting a group's holder: one `Op::Spread` giving its live pushes to the next member, from the before-capture,
     added to batch 1's ops after its solves and skipped when `done` holds the receiver's spread node. A holder that
     loses only some of its nodes is re-solved in batch 1 (`surviving_nodes`, with `before`), and that write stands.
     `old_partners` and its batch go.
3. **Docs.** track-rules.md R8: "A platform change moves each track only by the change it makes to that track's push;
   gaps and earlier curves stay." (code: `spread_delta`, `apply_spread_updates`). track-and-service.md: the sentence
   "leaves staying tracks and their gap in place until the next platform edit" ends at "in place".

## Depends on T-6577's exact shape
- Batch 1 / batch 2 split and `SpreadPlan::was` (landing 1); `was` gains the platform list here.
- T-6634: `PendingTrackDrop` gone and `own_station_edit` deciding after the edit. If T-6634 has not landed, this task
  waits; it does not touch `PendingTrackDrop`.
- B keeps `old_partners` in batch 2 ("T-6578 removes it"); this removes it.
- Lengthening onto track that holds its own shift (T-6576's "pushed twice" note) can't happen: the platform walk already
  stops at a joint whose own offsets differ (`continues_across`, `Meets::Shift`; t5230 expects `PlatformRoom:Shift`).

## Deletes
- `SpreadPlan::old_partners`, its capture in the before-capture (`stored_spread_group` + `covered` per member) and the
  restricted refit loop in `apply_spread_updates`. About 40 lines out, 70 in.

## Readers (search of master 3584e6e65; ops.rs lines move with T-6577)
```
spread_groups            net/spread.rs:1013 (owner) 579 606 967 1008 1696
SpreadAsk                net/spread.rs:62 (owner) net.rs:1674  spread.rs:573 579 605 1007 1524 1695  world/ops.rs:298 341
compute_station_spread   net/spread.rs:576 (owner) 573  world/ops.rs:298 341
compute_station_spread_full  net/spread.rs:572 (owner) 567  world/ops.rs:301 411 421 1196  wasm/move_plan.rs:623
                         tests: mend_tests.rs:928  platform_cover_tests.rs:62 121 132 133  spread_tests.rs:1999
refresh_stored_spread_s  net/spread.rs:600 (owner) world/ops.rs:295 463  spread_tests.rs:1920
station_spread_as        net/spread.rs:563 (owner) spread_tests.rs:518 649 1246 1290
held_price               net/spread.rs:1690 (owner) 1703 1723     held_group  net/spread.rs:1701 (owner) 1785
edge_add_price           net/spread.rs:1777 (owner) wasm/platpic.rs:573
spread_split             net/spread.rs:1711 (owner) 1771 1788  net/store.rs:763 776  world/history.rs:923 934 1031 1061
old_partners             world/ops.rs:1009 (owner) 198 207 323 333 1132 (+ PendingTrackDrop :993, :1293 until T-6634)
cluster_spread_ops       world/ops.rs:157 (owner) 246  wasm/move_plan.rs:627
station_track_shift      net/spread.rs:875 (owner) net/spread/parting.rs:100 (seam_choice, called at spread.rs:1151)
surviving_nodes          world/ops.rs:1007 (owner) 203 1119 1315
stored_subset_pushes     net/spread.rs:1001 (owner) 1642 1648 1651 1653 1660   (unchanged: prices a subset, no rail)
```
Owners after: a push, `Station::spread`, written by its own edit through `spread_delta`; the held plan, `planned_spread`
(and, per lane inside another station's walk, `station_track_shift` through the same per-lane step).

## What the player will see
After deleting a track at a station, the gap stays when you later lengthen the station or change its platforms.
Lengthening moves the curves out with the platform ends and leaves every track's sideways position as it was. Adding,
removing or converting a platform moves only the tracks that platform pushes. A station whose curve 0.5.0.2 lost gets
it back at its next platform edit (a 3-6 m jump then; her approved row). Deleting one of two side-by-side stations moves
no rail: the tracks of the one deleted keep their curve too, now held by the station that stays. Quotes for held sides
equal what Construct charges, also after a delete. Changelog (track, fix): "Lengthening a station or changing its
platforms keeps the gap left by a deleted track". No new or changed text.

## Not asked for
Nothing to build. Two ideas for her:
- Deleting one of two side-by-side stations keeps the deleted one's curves on its tracks (it follows from "never tidies
  up"). Straightening them instead needs each push to remember which station's platform it serves (a save field). Want it?
- Lengthening a station onto track drawn off its own curve is refused ("platform can't reach") since T-6576. It could be
  allowed, pushing that track only by what it doesn't already hold. Want it?

## Edit time and derived state
Per own edit or held price: one more `lane_shifts` per platform group (a `lanes_around` query, local to the piece), no
walk. `station_track_shift` on a held station: one more `lane_shifts` per walk stop at it, no walk (as today's branch). `held_price` runs inside `spread_split` for built held stations only. No whole-world scan in a loop, no cache
skipped, no whole-save work per edit or preview. Derived state: none new; the old solve is read from the before-capture.

## Tests (wasm/spread_tests.rs; fixtures: `route(6)` + `place(.., TEMPLATE_ISLAND, 6, ..)` and the middle deletes of
`t6554_platform_edit_after_add_or_middle_delete`; side-by-side: `t4941_side_by_side_stations_on_parallel_pieces_share_one_strip`;
held quote: `t6472_held_edge_add_hover_quote_charge_agree`, `t5170_r3_laid_edit_of_station_with_held_sides_checks_held_plan`;
rails: `snapshot_rails`, `assert_rails_kept`)
- **New, failing today**: six tracks, island, middle two deleted, lengthen 20 m: every push's `d` and `l` equal to
  before to 1 mm, each flat span 10 m longer each end; rails between the old platform ends kept to 1 mm (gap kept).
  The same with a platform added on an outer track, and with side converted to island on one track: tracks that change
  doesn't push keep `d` to 1 mm.
- **New**: lengthen 20 m and back to the old length: stored pushes equal to the byte to before.
- **New**: a station's stored pushes emptied (`Op::Spread` empty through `sketch`, the lost-curve case), then lengthened:
  its pushes equal a fresh `compute_station_spread_full`.
- **New**: side-by-side pair, delete the holder; then the pair rebuilt, delete the other: every rail kept to 1 mm; I3 clean.
  Also a two-node holder losing one node: its pushes are batch 1's solve (equal to before to 1 mm), not the hand-over.
- **New**: built station with held sides, a middle track deleted: the quote (`spread_split`, `edge_add_price`) equals
  what Construct charges; also with a second station placed so its curve's walk stops at the held one (`seam_choice`).
- **Strengthened**: `t6554_platform_edit_after_add_or_middle_delete` step 2 also asserts both halves' pushes unchanged to 1 mm.
- **Kept as written**: both t6443 tests, T-6577's three tests, the t5170 and t5461 tests, t6472, the t6554 and t6519
  tests, `t5230_spread_quad_extend_and_outer_delete_preserve_positions`.
- Edit table: if T-6606 has landed, its rows held to T-6578 (lengthen after a middle delete, side-by-side delete) must
  hold: clear their marks. If `t4941_add_and_remove_track_preserve_island_faces_and_spread`'s T-6610 mark reports "no
  longer faults", clear it and say so (T-6610 may then close).
- **Least sure of**: that the pinned re-solve gives a station's stored curve lengths to the byte when nothing near it
  changed (the lengthen-and-back test shows it). If not, report the push and field; don't store `l` around it.
- **Stop rule**: any other expectation change, or edit table failures above master's in the same run: stop and report
  the test, expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/gates.mjs --change fix
```
Budget: "Trip figures, sim"; no figure diff in the tree, no benchmarks. The rework's game run on her Berlin save is the
orchestrator's, at landing, on the tree's wasm: the worker's budget row has none, and edits on an old save are for
information only (her 12-14). Load `artifacts/trainworld/scratch/orchestrator/berlin/trainsworld-berlin-day-2.save`
with `node trainworld/checks/play.mjs`, lengthen Berlin Central 20 m (its 0.5.0.2-lost curve comes back), screenshot.

## Production files
```
trainworld/sim/src/track/net/spread.rs#SpreadAsk#spread_groups#spread_delta#compute_station_spread#refresh_stored_spread_s#planned_spread#station_spread_as#held_price#station_track_shift
trainworld/sim/src/track/world/ops.rs#apply_spread_updates#SpreadPlan#plan_spread_edits
trainworld/sim/src/track/wasm/spread_tests.rs#t6578_a_lengthen_keeps_the_gap#t6578_a_lengthen_and_back_keeps_the_store#t6578_a_lost_curve_comes_back#t6578_side_by_side_delete_moves_no_rail#t6578_held_quote_after_a_delete#t6554_platform_edit_after_add_or_middle_delete
trainworld/sim/src/track/wasm/edit_table_tests.rs   (held marks only, if T-6606 landed)
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
```

## Goals, order, estimate
- T1: true for platform edits after this; still untrue: a linked single follows live (T-6580), adding back and
  widening (T-6610, T-6611), passing tracks near joints (T-6579).
- After T-6577 and T-6634. Can run beside T-6579 (no shared function). Not beside T-6580: both edit
  `apply_spread_updates`.
- About 95 worker min (spread_delta and the ask 25, planned_spread, held callers and `station_track_shift` 20, ops
  wiring and hand-over 15, tests 20, runs 15). Nearest: T-6443 84, T-6414 101, T-6576 118 launch to land (landings.jsonl, launches.jsonl).
  Builder: Astra.

VERDICT: simplest

**Settled 12-15 (orchestrator 8, from the goals):** (1) REPLACED 12-15 by orchestrator 11 after check tc6578 (artifacts/trainworld/review/tc6578/): a lone island already straightens on delete. Leaving a deleted side-by-side station's curves would let a later island placed just past the remaining platform stack its push on the leftover (extra bend, or a "no room to spread" refusal), which breaks GOALS Track 4 (no refusal outside overlap, platform, place limits). So deleting a station is a platform edit like any other: `spread_delta` with the deleted station's platforms in `before` and not in new, so the stations that stay lose exactly the deleted one's contribution and keep everything else (gaps, their own curves). Track 1 allows it (the player edited that station). No new save field, no delete special case; the holder hand-over stays for the list. (2) Lengthening a platform onto track drawn off the station's own curve must not be refused: GOALS Track 4 allows refusals only for overlap, running into a platform, or the place's limits; filed as T-6647.
