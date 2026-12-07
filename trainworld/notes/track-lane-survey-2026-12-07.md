# Track lane survey, 2026-12-07 (read-only, no cargo)

Paths are under `sim/src/track/`. Causes are read from the code, not reproduced.

## T-5591: split flips a by-track station
- Files: `world/ops.rs`.
- Structural: no.
- Cause: `flip_b` (ops.rs:852) skips by-track nodes. When the split flips the node's axis, `axis_swap`
  (net/stations.rs:532) reads each `PlatformAt::Slot(s)` mirrored, and the runs' sides stay as they were.
- Fix shape: drop `!n.by_track(b_node)`; in the same batch swap run sides and push an `Op::Station` with each
  Slot turned into `count-1-s` (`slots_moved`).
- Check while fixing: whether anything else stored at the node counts along its axis.
- Scene: none in the library fits (its station-tool stations are off-node anchors, as read from the code, not run).
  Use a node station as `addtrack_tests.rs` `scene(true)` builds it, then Add a track, then split.

## T-5546: added track at a node station breaks I2
- Files: likely `world/ops.rs` only. If a break remains: `wasm/oneway.rs` (`axis_relay_ops`, `through_station`),
  `wasm/links.rs` (Slot shift, :1532) or `wasm/crossings.rs` (`add_track_plan_on`).
- Structural: no.
- Likely cause: the same as T-5591. The test's own comment (addtrack_tests.rs:672) says the stub's cut turns M's
  port sides round while its `Slot` platforms stay. Which step breaks I2 was not run.
- Test: the existing `t5430_added_track_at_node_station_goes_through` (its own node scene; no library scene fits).
  Its `node_platforms(m).count() >= 1` assert allows the bug and can be tightened.
- Do T-5591 and T-5546 as one agent.

## T-5596: lengthening a loop skips end shapes
- Files: `wasm/stations.rs` (`extend_loop_op`). `world/reroute.rs` (`laid_by`) only if fixed there instead.
- Structural: no.
- Cause: the doubled part `p` is in `laid` but the join deletes it. The surviving loop piece gets concatenated
  eases (`joined_eases`), which `laid_by` reads as set by the edit, so `end_ops` skips it.
- Fix shape (untried): after the rekey sketch, sketch and keep `end_ops(&part_ids)` before computing the joins,
  so the joins carry the end shapes.
- Scene: `single_loop()`, Loop lengthened 60 to 120 m; assert `end_eases` over all pieces is empty.
  `eased_joint()` has no loop station.

## T-5501: retire track purpose
- Files (Rust): `tracks.rs`, `compile.rs`, `net.rs`, `net/{store,corridor,cycle,paths,validate}.rs`, `perdir.rs`,
  `platgoal.rs`, `overtake.rs`, `world/impact.rs`, `loops.rs`, `passing.rs`, `save.rs`, `save/{decode,encode}.rs`,
  `wasm.rs`, `wasm/{purpose (deleted),copy,crossings,lines,platforms}.rs`.
- Files (app, under `app/src/`): `workers/{clockEdits,clockQueries,editTraits,protocolEdits,protocolState,stateRowsParts,
  clockSnapshot}.ts`, `game/{types,issues}.ts`, `ui/inspector/TrackInspector.tsx`, `i18n/`.
- Structural: yes. `TrackRec::only`, `Track::only`, `Network::only_sets`; `TrackRec` literals in many test files.
  `LineSvc` and `Cycle` fields are not in the plan.
- Cause: dead feature. Plan in `notes/T-5501-prep.md`; its line numbers were not rechecked.

## With platform-joints (T-5579 + T-5574)
Assumed scope: `net/stations.rs`, `net/corridor.rs` (`alike_across`, `join_across`). Its tree was not read.
- T-5591 + T-5546: can run (no file overlap).
- T-5596: can run. `wasm/stations.rs` is not `net/stations.rs`, but it calls the merge check through
  `unjoin_near_after`, so rerun its test after platform-joints lands. If T-5574 ends up editing `wasm/stations.rs`,
  they overlap.
- T-5501: cannot (`net/corridor.rs:325`, inside `alike_across`). Run it alone, last: it is structural.
- T-5596 and T-5591 + T-5546 can also run beside each other: no file named for one is named for the other.
