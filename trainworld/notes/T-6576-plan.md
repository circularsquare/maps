# T-6576 plan: new track starts on the rail as drawn (rework task A)

Read-only plan, 12-15, on master 5d228e1cd as it will be after T-6518 (notes/T-6518-plan.md; its tree had only started).
Paths under `trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`. Rework: artifacts/trainworld/
scratch/orchestrator/simplify-track/rework-plan.md sections 1, 3 (A), 5. Nothing was run. **Two landings, Astra.**

**Settled 12-15 mid-build (orchestrator 8, after d6576's diagnosis review/T-6576-diagnosis.md):**
1. Ramp blend (`ramp_lens`, `end_eases`): a piece between two wider ends blends their widths only where the end ramps overlap; otherwise its middle returns to its own pitch (t5399's 400 m connector). No bulge wider than either end (t5399's 140 m case expects spread_w).
2. Clearance siblings (`spread_siblings`, R87): an arm that meets the pushed track at the fork's own joint is a sibling, not a neighbour, for clearance; diamonds unchanged (t6121).
3. Closing a spread (`seam_choice`): only a real loose end may close a spread; a Loose stop at a joint where track carries on stays open and keeps its push to that joint (t6414 holds-to-the-parting).
4. Expected results changed as following from this plan's rule (no edit copies a push onto new track): t6183, t6414 parting-right and the after-station halves, three t6433 tests, t6417, t5230 (PlatformRoom {meets: Shift} until T-6578), t5796 (drift under 1 mm after delete and undo). Test slips: t6414 a-double lengthens 220 m, t6070 case 7 drops its recompute precondition.
5. Track rules stay no longer than on master (goal T8): each rule above replaces wording, and the deleted push copying and StationCurve refusal take their rows with them.

## Model and invariant
**New track stores its whole shift in its own records: a stroke aims at the drawn rail (`Rail::off_at`) and its ends
are eased in the drawn frame only. A station's push never lies on track that holds its own shift: the station's solve
stops at such a joint and holds its push there, and that station's edit then eases the track's end onto its rail.**
So no edit copies a push onto new track (`carried_pushes` goes), one frame remains (`EndFrame` goes), and E29
(`StationCurve`, "can't decide which push to carry") has nothing left to refuse.
"Holds its own shift" is one predicate, `holds_own_shift`: at a joint the station-free rails (`node_rail`: own offset,
stored ramps, E16 ends, no pushes) of the walked track and the track beyond differ by more than `MEET_M`. It reads
stored records at the act. Track laid before a station, or after it where its push is zero, meets and is walked as today.

**Why nothing simpler works.** The rework's A (delete the carry only) bakes the push into a straight-on double's offset;
the station's next solve (`way_out`, `walk_legs` walk one-to-one joints and branches) pushes it again, a 3 m jump on
lengthen, and deleting the station leaves a 3 m gap (`t6414_a_double_off_a_quad_carries_straight_on` deletes it and
asserts the joint). Storing the push on the station instead is the carry being deleted. The stop is also the line
T-6518 asked T-6578 to add ("counts the push twice"). The re-ease is rework B's "In:" item, moved here; I3's
forgiveness of it is the rework's T-6519 item 3, which landed without it (`rails_kept` forgives push changes only).

## Split
- **Landing 1, T-6576, about 100 min.** Edit time only. The load keeps T-6518's carry, so `carried_pushes`,
  `opened_spreads` and `EndFrame::Laid` live one more landing with the load as their only caller.
  Stop rule: the tests below pass, and the edit table's other failures equal master's in the same run.
- **Landing 2, new task {after:T-6576}, about 50 min**, line track-simplify. "Old saves keep their station-end ramps as
  saved." Context: after T-6576 the load still carries old ramps' pushes into station lists, the last caller of that
  code. Goal: a level 73-86 save loads with every rail where saved; the carry code and the dead refusal text go.
  Stop rule: `t6518_held_saves_keep_station_pushes` shows every rail equal to 1 mm; held-saves.mjs passes.

## Changes, landing 1
1. **wasm/route.rs `end_target_offs`** returns one offset, the drawn rail (`off_at`; no `unpushed_at`, no `- push_at`,
   no `even_hold`). **`route_end_targets`** returns targets only; in `route_op_as` `aim` is the targets, so stored
   offsets (`cm`, blend) carry the station's share. A held end runs straight on; a stroke off a curve starts on the rail
   and runs through the clicks (the rework's "eases back" is the lead to the first click, no ramp record).
2. **world/reroute.rs `apply_rerouted_inner`**: `end_ops(.., Drawn)`; the `carry_spread_ops` call, its `opened_spreads`
   and `plan.refused` go. **wasm/mend.rs** `mend_one` Drawn; `keeps_mend` loses the carry clause.
3. **world/ops.rs**: `SpreadPlan::refused`, its emptiness test and the `StationCurve` raise go.
4. **The stop.** net/spread/way.rs: new `Network::holds_own_shift`. `way_out` takes no step (track_step or conn
   branch) onto such an end; `walk_legs` drops such ends from `next` before `loose`, so all dropped is `Stop::Loose(at)`.
   net/spread.rs `room_out`: a way ended at such a joint is `Stop::Loose` (push held to the joint, which still meets).
5. **The re-ease.** world/ops.rs `apply_spread_updates`, after all three spread batches: at the end nodes of pieces in
   the changed owners' old and new pushes (the old list read before the batches), each track end that `holds_own_shift`
   against a track across lying on one of those pieces, pushed now or not (after a station delete nothing is pushed),
   as `LaidEnds::tracks`, through `end_ops(Drawn)`, merged into `inv`. One place: `sketch_spread` and station removal get it.
6. **invariants.rs**: `RailPoint` keeps its piece's pre-edit `TrackEase` list (or the point's `laid_at`), filled by
   `rail_points` from `EditProbe::before`; `rails_kept` / `station_owners` then forgive a point inside an end ramp the
   edit changed, at a node where an edited owner's push changed. Nothing else is forgiven.
7. **Docs.** track-rules.md R59: "New track off a station's curve starts on its drawn rail and keeps its own shape;
   that station's later edits ease only its end." (code: `end_eases`, `holds_own_shift`, `apply_spread_updates`).
   E29 row goes; R5, R6 code columns lose `even_hold`. track-and-service.md: the E29 sentence goes.

## Changes, landing 2
- **world/load.rs `ends_push_free`**: the `WithPushes` half goes (ramps stay as saved, rework section 5); the `None`
  arm, unchanged otherwise, now sets `ends_state = PushFree` itself. **net.rs `EndsState`**: `WithPushes` folds into
  `PushFree`; save/decode.rs follows. `save.rs` `PUSHFREE_LEVEL` loses its last code reader (decode.rs) and stays as a
  level marker (save-levels/T-6070.level names it; t6070 decodes at it), its comment saying so.
- **reroute.rs `apply_rerouted_inner`, `end_ops`**, mend.rs, history.rs: the frame argument goes. Test callers of
  `EndFrame::Laid` lose it: spread_tests.rs `t5127_*`, `t5880_station_past_extension_keeps_rails_joined` (two),
  `t6115_*`; offset_tests.rs `t6233_*`, `t5578_*` (two), `t5596_*`, `t5724_*`; save/tests.rs `t5474_*`.
- **ends.rs**: `EndFrame` and `end_off`'s frame (drawn only), `opened_spreads`, `CarriedSpread`, `ramped_ends` go.
  **reroute.rs `carry_spread_ops`**, **way.rs `carried_pushes`**, **parting.rs `even_hold`, `held_push`** go
  (`is_held`, `even_profile` stay: `even_stop`, `spread_group`).
- **net.rs `Issue::StationCurve`**, its arms in wasm/copy.rs `named`, wasm/rebuild.rs `culprits`, issues.ts `TEXT`,
  `issues.stationCurve` in context.json, 16 messages, 15 sources. Docs: R8, R85, R59 code columns.

## Deletes
- Landing 1: edit-time carry in `apply_rerouted_inner`, `SpreadPlan::refused` and the raise, `keeps_mend`'s clause,
  the push and three `even_hold` calls in `end_target_offs`, E29 row. About 40 lines out, 75 in.
- Landing 2: `carried_pushes` (about 185 lines), `carry_spread_ops`, `opened_spreads`, `CarriedSpread`, `ramped_ends`,
  `even_hold`, `held_push`, `EndFrame`, the `WithPushes` load step and state, `Issue::StationCurve`, 2 arms, issues.ts
  entry, 32 i18n lines. About 330 out.

## Readers (search of master 5d228e1cd; T-6518 moves the load lines and adds `carry_spread_ops`)
```
end_target_offs     wasm/route.rs:1692 (owner) 1675      route_end_targets  route.rs:1669 (owner) 1204
even_hold           net/spread/parting.rs:176 (owner)  net/spread/way.rs:304  wasm/route.rs:1700 1723 1791
held_push           net/spread/parting.rs:167 (owner) 186
carried_pushes      net/spread/way.rs:279 (owner)  world/reroute.rs:129 (carry_spread_ops after T-6518, + world/load.rs)
opened_spreads      ends.rs:393 (owner)  world/reroute.rs:127  wasm/mend.rs:259  world/load.rs:269 280 293  spread_tests.rs:4057
EndFrame            ends.rs:30 (owner) 90 166 247  world/reroute.rs:2 119 426  world/history.rs:456  world/load.rs:195 222 297
                    wasm/mend.rs:293  save/tests.rs:1948  offset_tests.rs:639 679 2349 2405 2438 2487  spread_tests.rs:1602 1685 1731 3776
SpreadPlan.refused  world/ops.rs:1018 (owner) 206 215-217  world/reroute.rs:146
StationCurve        net.rs:1055 (owner)  world/ops.rs:217  wasm/copy.rs:93  wasm/rebuild.rs:910  app/src/game/issues.ts:42
                    i18n/context.json:1228  messages/en.json:1230 (+15)  sources/*.json (15)  docs/track-and-service.md:706
                    offset_tests.rs:2725  spread_tests.rs:2082 2084
keeps_mend          wasm/mend.rs:254 (owner) 251 273 384  mend_tests.rs:272
ramped_ends         ends.rs:370 (owner)  world/load.rs:232  spread_tests.rs:4056
EndsState::WithPushes  net.rs:1470 (owner)  save/decode.rs:61  world/load.rs:230  spread_tests.rs:3905
way_out             net/spread/way.rs:468 (owner)  net/spread.rs:636 1132  net/spread/parting.rs:80  way.rs:224
walk_legs           net/spread/way.rs:92 (owner) 203 207 346 386        room_out  net/spread.rs:1427 (owner) 1145
apply_spread_updates  world/ops.rs:172 (owner)  world/reroute.rs:182  world/history.rs:471 487
RailPoint           invariants.rs:414 (owner)  rail_points :273 (fills, :282)  EditProbe::before :523 (calls :544)  rails_kept :629
PUSHFREE_LEVEL      save.rs:464 (owner)  save/decode.rs:60  net.rs:1471 1473 (comments)  spread_tests.rs:3815 3904 ff (t6070)
```
Owners after: a track's shift, its `TrackRec` offset and `TrackEase` list; a push, `Station::spread` (`Op::Spread` only).

## What the player will see
Track drawn off a station's curve starts exactly on the rail you clicked and runs where you drew it. "Track can't join
both tracks where a station is curving them apart." no longer appears; that track is laid. A double drawn off a held
station end still runs straight on. Lengthening, changing or deleting that station later leaves track drawn off it in
place and bends only its end onto the moved rail (before, it moved with the station). Changelog (track, fix): "Track
drawn off a station's curve starts on the rail you clicked and is no longer refused there". Strings: that refusal,
old -> removed (text deleted in landing 2). Landing 2: old saves load track off station ends exactly as saved; no item.

## Not asked for
Nothing: each visible change is in the give-up list she approved 12-14. Idea: with ghost and laid end now one rail,
T-6479 (slow ghost off a station end) could draw that ghost in the page, with no worker round trip.

## Edit time and derived state
Faster: the carry's `spread_all` and stroke walks per edit go. The stop is two `node_rail` reads per step; the re-ease
covers only end nodes of the changed station's push pieces. No whole-world scan in a loop, no cache skipped, no
whole-save work per edit or preview. Derived state: none new; where a walk stops is read from stored records at the act.

## Tests, landing 1
- **Changed on purpose** (her "that refusal is gone", "each track stores its own shape"): `t6114_a_refused_turnout_ghost_starts_on_a_drawn_rail`
  and `t5880_branch_on_station_s_stays_at_click` (2 to 1 at an island dead end): laid, end within 1 mm of its drawn
  rail, ghost end equals laid end. `t6414_a_double_off_a_quad_carries_straight_on`: no push on the double in the
  station's list; its offsets at every 5 m equal master's; after `set_station_props` to 280 m its rails are unchanged
  and the joint meets; after `remove_station` the joint meets and rails past the ramp are unchanged. A test reading the
  station's list for a push on a piece the edit laid (`t6115_*`, `t6478_*`, `t6395_*`, `t6501_extending_from_station_keeps_placed_track`,
  `t5170_multiple_joins_in_one_batch_compose_carried_spreads`, `t6433_a_double_drawn_straight_ahead_off_a_station_keeps_its_offset`)
  changes only to read drawn rails: placed rails equal to 1 mm (`snapshot_rails`), new ends within 1 mm.
  `t5880_station_past_extension_keeps_rails_joined`: step 1 becomes "ext holds its own end ramp, the station's list
  has no push on ext, rails meet at nb, platform at 5 m"; step 5's "ext_b has no eases" becomes "ext_b holds an end
  ramp". Steps 2-4b hold as written (the delete re-eases ext to 2 m; a re-added station walks onto a bare ext).
  `t5127_extending_past_dead_end_island_station_keeps_station_s` (R59's old "takes the rest of the curve"): steps 1, 2
  hold; steps 3-5 become: ext's own ramp narrows 10 m to 4 m spacing monotonically with no curve under the kind's least
  radius, and the 80 m stub meets at the joint and reaches 4 m spacing by its end; step 4b reads the drawn frame.
  A test whose `end_eases(.., Laid).is_empty()` ("every end meets") fails on track laid off a station reads `Drawn`.
  **Any other expectation change: stop and report** the test, expected, got.
- **Fixture only, expectations unchanged**: `t6070_old_station_ends_lose_the_push_on_load` (load is landing 2's).
  `make_old` sets ext's eases to the old record of (drawn e end minus ext's own offset), replacing what ext holds;
  case 2 removes the station before `make_old`; case 3's clean world lays ext before placing the station, so the
  solve pushes ext and no ramp holds a push. Its asserts stay as they are.
- **New edit-table rows** (wasm/edit_table_tests.rs; copy `Shape::station_table`, `extend`; new `Edit::Branch`,
  `Lengthen`, `RemoveStation`): 2 and 4 tracks, side/island/outer, plain joint 30/50/100 m past; steps [Branch],
  [Branch, Lengthen(280)], [Branch, RemoveStation]. All Laid; no I3/I5 break or overlap. Island rows refuse on master.
- Not on her Berlin save (rework's "stations 37 and 41"): edits on old saves are out (CLAUDE.md, her 12-14).

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
npm run check --prefix trainworld/app
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/gates.mjs --change fix
```
Landing 2 adds `node trainworld/checks/i18n.mjs --no-scan`, the ignored `t6518_held_saves_keep_station_pushes`
(`-- --ignored --nocapture`; it asserts every rail equal to 1 mm) and `node trainworld/checks/held-saves.mjs`. Budget:
"Trip figures, sim"; no figure diff in the tree, no benchmarks.

## Production files
Landing 1:
```
trainworld/sim/src/track/wasm/route.rs#end_target_offs#route_end_targets#route_op_as
trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner
trainworld/sim/src/track/wasm/mend.rs#mend_one#keeps_mend
trainworld/sim/src/track/world/ops.rs#apply_spread_updates#SpreadPlan
trainworld/sim/src/track/net/spread/way.rs#way_out#walk_legs#holds_own_shift
trainworld/sim/src/track/net/spread.rs#room_out
trainworld/sim/src/track/invariants.rs#rails_kept#station_owners#RailPoint#rail_points#EditProbe
trainworld/sim/src/track/wasm/edit_table_tests.rs#Edit#apply#branch_off_a_station
trainworld/sim/src/track/wasm/spread_tests.rs#t6414_a_double_off_a_quad_carries_straight_on#t5880_branch_on_station_s_stays_at_click#t5880_station_past_extension_keeps_rails_joined#t5127_extending_past_dead_end_island_station_keeps_station_s#t6070_old_station_ends_lose_the_push_on_load#t6115_tracks_carry_on_one_to_one_from_a_station_curve#t6478_branch_off_single_past_closed_curve_keeps_placed_rails#t6395_a_branch_on_a_station_curve_matches_a_fresh_spread#t6395_carrying_on_into_a_platform_just_past_a_station_says_why#t6501_extending_from_station_keeps_placed_track#t5170_multiple_joins_in_one_batch_compose_carried_spreads#t6433_a_double_drawn_straight_ahead_off_a_station_keeps_its_offset
trainworld/sim/src/track/wasm/offset_tests.rs#t6114_a_refused_turnout_ghost_starts_on_a_drawn_rail
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
```
Landing 2 (T-6518's note: its `world/load.rs#ends_push_free` and `world/reroute.rs#carry_spread_ops` go here):
```
trainworld/sim/src/track/world/load.rs#ends_push_free
trainworld/sim/src/track/world/reroute.rs#carry_spread_ops#end_ops#apply_rerouted_inner
trainworld/sim/src/track/ends.rs#EndFrame#end_off#end_target#end_eases#opened_spreads#CarriedSpread#ramped_ends
trainworld/sim/src/track/net/spread/way.rs#carried_pushes
trainworld/sim/src/track/net/spread/parting.rs#even_hold#held_push
trainworld/sim/src/track/net.rs#Issue#EndsState
trainworld/sim/src/track/save.rs#PUSHFREE_LEVEL
trainworld/sim/src/track/save/decode.rs#*
trainworld/sim/src/track/wasm/copy.rs#named
trainworld/sim/src/track/wasm/rebuild.rs#culprits
trainworld/sim/src/track/world/history.rs#sketch_ended
trainworld/sim/src/track/wasm/mend.rs#mend_one
trainworld/sim/src/track/wasm/spread_tests.rs#t6070_old_station_ends_lose_the_push_on_load#t5127_extending_past_dead_end_island_station_keeps_station_s#t5880_station_past_extension_keeps_rails_joined#t6115_tracks_carry_on_one_to_one_from_a_station_curve
trainworld/sim/src/track/wasm/mend_tests.rs#t6518_held_saves_keep_station_pushes
trainworld/sim/src/track/save/tests.rs#t5474_pre_ends_save_stores_ends_once_on_load
trainworld/sim/src/track/wasm/offset_tests.rs#t6233_single_between_tracks_runs_straight#t5578_cut_and_laid_parts_meet_at_every_end#t5596_lengthened_loop_meets_at_its_new_ends_and_runs_on_unbroken#t5724_laid_ends_meet_after_passing_tracks_and_a_lengthened_loop#t5578_loop
trainworld/app/src/game/issues.ts
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/*.json
trainworld/app/src/i18n/sources/*.json
trainworld/docs/track-rules.md
```

## Goals
- T1: still untrue: other stations re-fit after a station edit or Construct (T-6577), platform changes close gaps
  (T-6578), a linked single follows its track live (T-6580), adding back or widening moves kept rail (T-6610, T-6611).
- T4: true for station curves after landing 1; still untrue: ramps while spread (T-6534), stops across street tram
  (T-6497), platforms per track (T-6492); the passing-tracks button refusal is T-6579.
- T5: true off station curves after landing 1; still untrue: track moved off a platform (T-6481), which track was
  clicked (T-6482, T-6483).

## Order, notes, estimate
- After T-6518. For T-6578 (C): its "pushed twice" line is covered by the stop, except a lengthen whose platforms reach
  onto a piece that holds its own shift (it becomes a lane, not a walk); C's plan should say. For T-6577 (B): the
  re-ease and I3 forgiveness are done here. T-6606 also edits edit_table_tests.rs: a rebase only.
- Landing 1 about 100 min (route 15, edit-time frame and carry 10, stop 20, re-ease and I3 20, tests 20, runs 15);
  landing 2 about 50 (deletes 20, i18n 5, tests 10, runs and held saves 15). Nearest: T-6604 (old-save conversion,
  Astra) 82 worker min; T-6414 101, T-6443 84 min launch to land. The rework's 90 left out the stop and the re-ease.
- **Least sure of:** that `holds_own_shift` never fires on a network laid the game's way before landing 1 (every joint
  meets in the laid frame then). If any existing test or table row changes because of it, stop and report the joint.

VERDICT: simplest
