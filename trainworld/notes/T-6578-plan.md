# T-6578 plan: platform changes keep the gaps you left (rework task C)

**Call made mid-build, 12-15 14:30 (orchestrator, answering t6578's question 1):** Answer (orchestrator 13): the invariant is quote == charge, computed by one path. 20d71f182 (T-6577) already settled that the held Construct quote INCLUDES the once-only neighbour re-curve, so don't exclude neighbour cost increases from the charge. First confirm with your diagnostic which sign the batch-2 built-spread delta has here. If it is a decrease (charge below quote, as 6.14M vs 5.74M suggests), it is a refund, and the no-refund rule drops it: your Derived amount in ops.rs, consumed by history.rs, is approved for that, in both commit_with and trial_light. If an increase can ever reach this path, it must be in the quote through the mechanism 20d71f182 added, not a new preview walk; report it if that mechanism can't see it. Name the rule rows you rely on in your report. Question: "T-6578 held quote test on seamed_pair after deleting a middle track now reaches a held seam. Hover and quote 6.13865052M, charge 5.73614872M. commit_with and trial_light include the built-cost change from batch 2 neighbour curve refresh while the quote only prices the held group. Diagnostic rerun waiting on cores to confirm. If confirmed, I recommend excluding the batch 2 built-spread delta from rise in both paths for held construction via one transient Derived amount in ops.rs consumed by history.rs, preserving the agreed quote and no-refund rule and avoiding another walk during previews. Alt"

Read-only plan, 12-15, on master 3584e6e65 (T-6576 landing 1 in, ed8db028c) plus T-6577 landing 1 and T-6634 as
notes/T-6577-plan.md writes them (neither on master yet). Paths under `trainworld/sim/src/track/` unless they start
with `trainworld/`. Rework: artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md sections 1, 2, 3 (C).
Nothing was run. Neon checks folded 12-15 (T-6578-check.md item 5; T-6578-check2.md item 5, the side-by-side delete).
**One landing, Astra, about 100 min. Local**: no field of Network, Tracks/TrackRec, LineSvc or Cycle,
no router or cycle writer, no shared test helper (`SpreadAsk`, `SpreadPlan`, `StationEdit` are spread- or check-local types).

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
- **Deleting a station of a side-by-side group is the same step** (settled at the bottom): the stations that stay are
  solved in batch 1 with `before` = the group's pushes and platforms before the delete (the deleted one's included) and
  new = their platforms now, so they lose exactly the deleted one's push and keep everything else. Their list is written
  to whichever node leads them now (`cluster_spread_ops`), so which station held it before is only node order: no
  hand-over, no delete case.
**Why nothing simpler works.** A whole solve reads only the track as it is now, so it can't tell a gap a player left
from room the station may close; the store is the only record of the shape. Storing per-platform contributions instead
(Fable's model) is a save level and a new record for what one subtraction gives. Copying stored pushes with no solve
would leave a lengthened platform's new part unpushed. Solving the delta per stored push (the rework's wording) breaks
where a lane spans several pieces or the store and solve disagree on lanes; per lane, inside the solve, has one owner.

## Changes
1. **net/spread.rs**
   - `SpreadAsk` gains `before: Option<&Before>`: the station group's stored pushes (as stored before the edit) and its platforms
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
   - Former partners: `record_neighbors` keeps capturing them as today (`old_partners`: each member of the edited
     station's `stored_spread_group` but itself, with the group's `covered`), and their loop moves from batch 2 to
     batch 1, after the edited stations' solves: each is solved with `allowed: Some(covered)` as today, `before` = the
     edited station's `was` entry (read, not copied), not strict, skipped when `done` holds it. A deleted or edited
     station is in no other list for them (a partner is another `StationId`, so not in `surviving_nodes`), and batch 2
     pinned would keep the deleted one's push. That one loop covers deleting the holder, deleting another member, and
     a middle delete that leaves two groups (each written to its own leader). A holder that loses only some of its
     nodes is re-solved in batch 1 (`surviving_nodes`, with `before`) as today.
3. **invariants.rs** `EditProbe::before` keeps each edit's group members before the edit (`StationEdit` gains them
   beside `owner`, from the `stored_spread_group` call it already makes). `station_owners` puts in `own` the owner now
   of each of those members still a station; that loop replaces today's single `edit.node` line. Deleting the holder
   then counts the station that stays as an owner of the edit: today it is only a neighbour, and once T-6577's
   `edit_neighbours` filters neighbours, one whose pushes sit on its own piece only would raise a false I3.
4. **Docs.** track-rules.md R8: "A platform change moves each track only by the change it makes to that track's push;
   gaps and earlier curves stay. Deleting a station counts as a platform change for the stations that share its
   spread." (code: `spread_delta`, `apply_spread_updates`). track-and-service.md: the sentence "leaves staying tracks
   and their gap in place until the next platform edit" ends at "in place".

## Depends on T-6577's exact shape
- Batch 1 / batch 2 split and `SpreadPlan::was` (landing 1); `was` gains the platform list here.
- T-6634: `PendingTrackDrop` gone and `own_station_edit` deciding after the edit. If T-6634 has not landed, this task
  waits; it does not touch `PendingTrackDrop`.
- B keeps `old_partners` in batch 2 ("T-6578 removes it"); this moves it to batch 1 with `before` instead (removing it
  would leave nothing to solve the stations that stay). B also edits `station_owners`' neighbour half; this edits `own`.
- Lengthening onto track that holds its own shift (T-6576's "pushed twice" note) can't happen: the platform walk already
  stops at a joint whose own offsets differ (`continues_across`, `Meets::Shift`; t5230 expects `PlatformRoom:Shift`).

## Deletes
- `apply_spread_updates`' batch-2 `old_partners` loop and its clause in batch 2's condition (the loop moves to batch 1).
- `station_owners`' single `edit.node` owner line (folded into the members loop).
- About 20 lines out or moved, 75 in. `old_partners` itself stays: it is the only list of the stations that stay.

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
stored_spread_group      net/spread.rs:475 (owner) 390 601 1630 1670 1677  readers.rs:102  wasm/kept.rs:272
                         world/ops.rs:1127  invariants.rs:551 627  tests: spread_tests.rs:789 806 4513 5180 5339
StationEdit              invariants.rs:475 (owner) 482 532 553 623     station_owners  invariants.rs:613 (owner) 659
cluster_spread_ops       world/ops.rs:157 (owner) 246  wasm/move_plan.rs:627
station_track_shift      net/spread.rs:875 (owner) net/spread/parting.rs:100 (seam_choice, called at spread.rs:1151)
surviving_nodes          world/ops.rs:1007 (owner) 203 1119 1315
stored_subset_pushes     net/spread.rs:1001 (owner) 1642 1648 1651 1653 1660   (unchanged: prices a subset, no rail)
```
Owners after: a push, `Station::spread`, written by its own edit (or its group's delete) through `spread_delta`; the
held plan, `planned_spread` (and, per lane inside another station's walk, `station_track_shift` through the same
per-lane step); whose pushes an edit may move, the edited station's group before the edit (`StationEdit`, read by I3).

## What the player will see
After deleting a track at a station, the gap stays when you later lengthen the station or change its platforms.
Lengthening moves the curves out with the platform ends and leaves every track's sideways position as it was. Adding,
removing or converting a platform moves only the tracks that platform pushes. A station whose curve 0.5.0.2 lost gets
it back at its next platform edit (a 3-6 m jump then; her approved row). Deleting one of two side-by-side stations
takes off only the push the deleted one's platforms added: the tracks then sit where the remaining station's platforms
alone need them. In a quad with a side station on each pair, deleting one puts the remaining station's pair back where
it was drawn and moves the deleted station's pair 3 m further out, so the remaining platforms keep their 6 m (as today).
A gap you left at the remaining station, and its own curves, stay where they were. Quotes for held sides equal what
Construct charges, also after a delete. Changelog (track, fix): "Lengthening a station or changing its platforms keeps
the gap left by a deleted track". No new or changed text.

## Not asked for
Nothing. (Lengthening onto track drawn off the station's own curve is no longer a question: settled, filed as T-6647.)

## Edit time and derived state
Per own edit or held price: one more `lane_shifts` per platform group (a `lanes_around` query, local to the piece), no
walk. `station_track_shift` on a held station: one more `lane_shifts` per walk stop at it, no walk (as today's branch). `held_price` runs inside `spread_split` for built held stations only. Former partners: the same solves as master's batch-2 loop, one batch earlier, plus one `lane_shifts` each. I3's members loop runs only with the checks on. No whole-world scan in a loop, no cache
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
- **New**, t4941's quad fixture: delete the holder: pushes as t4941 expects (deleted pair +6 m, remaining pair 0); the
  pair rebuilt, delete the other: the mirror; and once with the holder's push on a remaining track set 1 m off its
  solve (`Op::Spread` through `sketch`) before deleting the holder: that track keeps the 1 m. I3 clean in all three.
  t4941's 8 m doubles, delete the holder: I3 clean (the station_owners fix). A two-node holder losing one node: its
  pushes are batch 1's solve with `before`, equal to before to 1 mm.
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
  Also: a former partner's solve that errors (not strict) writes nothing, as master's loop does; after deleting the
  holder that leaves the remaining station unspread. Removing platforms only frees room, so it should not happen; if a
  test meets it, report it.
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
trainworld/sim/src/track/wasm/spread_tests.rs#t6578_a_lengthen_keeps_the_gap#t6578_a_lengthen_and_back_keeps_the_store#t6578_a_lost_curve_comes_back#t6578_side_by_side_delete_takes_off_only_its_push#t6578_held_quote_after_a_delete#t6554_platform_edit_after_add_or_middle_delete
trainworld/sim/src/track/invariants.rs#StationEdit#EditProbe#station_owners
trainworld/sim/src/track/wasm/edit_table_tests.rs   (held marks only, if T-6606 landed)
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
```

## Goals, order, estimate
- T1: true for platform edits after this; still untrue: a linked single follows live (T-6580), adding back and
  widening (T-6610, T-6611), passing tracks near joints (T-6579).
- After T-6577 and T-6634. Can run beside T-6579 (no shared function). Not beside T-6580: both edit
  `apply_spread_updates`.
- About 100 worker min (spread_delta and the ask 25, planned_spread, held callers and `station_track_shift` 20, ops
  wiring and the partners' loop 15, I3 owners 5, tests 20, runs 15). Nearest: T-6443 84, T-6414 101, T-6576 118 launch to land (landings.jsonl, launches.jsonl).
  Builder: Astra.

VERDICT: simplest

**Her 12-15, after the delete step was explained (the stations that stay lose only the deleted one's push): "okay i understand. yes current behavior seems fine".**
**Settled 12-15 (orchestrator 8, from the goals):** (1) REPLACED 12-15 by orchestrator 11 after check tc6578 (artifacts/trainworld/review/tc6578/): a lone island already straightens on delete. Leaving a deleted side-by-side station's curves would let a later island placed just past the remaining platform stack its push on the leftover (extra bend, or a "no room to spread" refusal), which breaks GOALS Track 4 (no refusal outside overlap, platform, place limits). So deleting a station is a platform edit like any other: `spread_delta` with the deleted station's platforms in `before` and not in new, so the stations that stay lose exactly the deleted one's contribution and keep everything else (gaps, their own curves). Track 1 allows it (the player edited that station). No new save field, no delete special case, no hand-over: the stations that stay are solved in batch 1 from the before-capture, and `cluster_spread_ops` writes their list to whichever node leads them now (check2 item 5, 12-15). (2) Lengthening a platform onto track drawn off the station's own curve must not be refused: GOALS Track 4 allows refusals only for overlap, running into a platform, or the place's limits; filed as T-6647.
