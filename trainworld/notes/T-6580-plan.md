# T-6580 plan: a single joined onto one track keeps its shape (rework task E)

**Call made mid-build, 12-16 00:58 (orchestrator, to t6580):** Heads-up: T-6564 (tree t6564) also changes sim/src/track/save.rs (a new LPN1 block for blueprint nodes). Keep your save.rs change to your own level constant and .level file; don't renumber or reorder existing levels or blocks. Whichever of you lands second rebases and takes the next free level/tag.

**Call made mid-build, 12-16 01:23 (orchestrator, to t6580):** Review findings: artifacts/trainworld/gemini/t6580-review.md (Neon, FAIL). The orchestrator's call on the failing test: the plan's intent (the end becomes loose once its host track is gone) stands; the test read the wrong field. Change connect_tests.rs:35 to assert what the review says (linked_ends empty and loose_track_ends contains [single, 0, 0]) instead of Join::Loose; this is not a change of expected result. Keep your save level; if T-6564 lands first, take the next free one at rebase. Fix the other findings, then run agent_cargo.py test --full, wasm, typecheck, held-saves.mjs and gates, and report. If a core wait blocks a test command, stop and name it; the orchestrator runs it for you.

**Call made mid-build, 12-16 01:55 (orchestrator, to t6580):** Diagnosis r-abc48e92 (Neon; reports.py is the orchestrator's, summarized here): the code is right; the held-save test measured from the wrong point. Piece 1262 on korea-1737 (level 41) is not a linked single; the 2 m Smooth ramp comes from store_missing_ends, which master also runs on saves below ENDS_LEVEL, so master puts it at the same place. All 28 PushFree saves pass with 0 failing pieces. Change only the test's setup (mend_tests.rs ~791-795): build 'saved' by decoding net, setting net.links_old = false and calling TrackWorld::loaded(net, false), so the earlier load migrations have run, then compare with load_fill(bytes, level). Expected results unchanged; covers all 40 held saves. Keep the conversion as is. Then run agent_cargo.py test --full, wasm, typecheck, held-saves.mjs and gates, and report. If a core wait blocks a test command, stop and name it.

**Call made mid-build, 12-16 02:27 (orchestrator, to t6580):** Diagnosis and review dg6580b (Neon, r-263b8937; notes/T-6580-diagnosis2.md in your tree): the code review passes on all four points, and station 698's push is the same push (d -3.0, same length) carried by Op::Split onto pieces 854 and 855, because mend_old_cycles lays turnback crossover 856 on piece 593 during load. Two things next. (1) Find whether master also lays crossover 856 on that save (master passes t6518, so most likely it does not): if it is new under your change, say why your conversion lets that crossover fit, and run held-saves.mjs --new <your tree WASM> on the Helsinki day-105 save to show whether its line routes change. (2) Make t6518_held_saves_keep_station_pushes compare each push by where it sits on the track (its place along the original piece, depth and length), not by piece id, so a later split during line repair doesn't count as a change. That is a setup change: every push must still be found with the same values. Then the full suite once (agent_cargo.py test --full), agent_cargo.py check, wasm, held-saves.mjs, gates, and report. A failing test: fix your own code; ask before you change any expected result.

Read-only plan, 12-15, on master 3584e6e65 (T-6576 landing 1 in) plus T-6577 and T-6634 as notes/T-6577-plan.md
writes them, and T-6578 (notes/T-6578-plan.md). Paths under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Rework: artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md sections 1 (correction
2), 3 (E), 5. Nothing was run. Neon check (T-6580-check.md item 5) folded 12-15. **One landing, Astra, about 95
min. Structural**: a never-saved Network field
(`links_old`, beside `conns_old`), a save level, and `Rail` (every reader of where a rail lies).

## Model and invariant
**Where a rail lies is read only from its own records and its station's pushes. A single linked onto one track of a
wider piece holds its end ramp in its own `TrackEase` records like any other track; nothing draws it from the track it
joins.** So deleting or moving that other track leaves the single's end where it is, and E16 has nothing left to say.
- Old saves (below the new level) get each linked end written once on load: the ramp E16 draws today (`end_ramp` with
  `old_ramp(1, d, len)`: Smooth, its lengths, `d` = the joined track's `stored_at` at the joint minus the single's own
  `stored_at` there, which already holds the single's existing ease records and pushes), as one more `TrackEase` per
  single, added beside the ones it has. Every rail draws the same across the load.
- A station edit that moves the joined track's rail at the joint eases the single's end onto it (T-6576's re-ease, which
  B moves after batch 2). Its selection changes from `holds_own_shift` to: every joined pair at the end nodes of the
  pieces the spread batches write whose drawn rails met (within `MEET_M`) before the batches and no longer meet after.
  That covers crossovers inside a station's curve (T-5796), which follow by E16 today, and leaves alone pairs that
  never met (fan-in and turnout leads, `is_non_meeting_2plus` in mend_tests.rs), which `end_target` would otherwise
  close onto the narrower track. A pair whose rails didn't move meets as before, so no separate "push changed" test is
  needed. `holds_own_shift` stays for the spread walk's stop.
**Why nothing simpler works.** Keeping E16 live leaves one rail position derived from another track: deleting that track
moves the single (her "a deleted track takes only itself away"). Freezing E16's value at edit time instead of load
would still need the live rule to read old saves. One write on load plus the re-ease every other track already gets is
the whole change.

## Changes
1. **drawn.rs**: `new_rail` and `node_rail` build rails with no linked ends (`Rail::ends` stays for leads'
   `moved_to`). `linked_end_offs` and `linked_offsets` go from the drawing path; the old rule moves into the one load
   step below as `Network::store_linked_ends`, with `linked_rail_source`.
2. **world/load.rs `resettle`**: when `net.links_old`, after `store_missing_ends` (pushes and stored ends are known
   then), `store_linked_ends` adds the records, touches those pieces, derives, clears `links_old`. **save.rs**: new
   `LINKED_ENDS_LEVEL` (the level this file adds, 95 unless another landing takes it first), listed in the level doc;
   `trainworld/sim/save-levels/T-6580.level` (no bytes: "single tracks joined onto one track store their own ends").
   **save/decode.rs** sets `links_old = level < LINKED_ENDS_LEVEL`; **net.rs** the field, never saved; **wasm/copy.rs**
   paste runs the same write for an old clip, where it settles `conns_old`.
3. **ends.rs**: new `Network::meeting_pairs(nodes)` (joined pairs whose drawn rails meet within `MEET_M`) and
   `Network::stale_ends(met)` (those of `met` that no longer meet), replacing the inline block T-6576 wrote in
   `apply_spread_updates`. **world/ops.rs**: `apply_batch` takes `meeting_pairs` of the end nodes of the pieces a batch
   writes, before applying it, for nodes not yet seen; after batch 2 the re-ease runs on `stale_ends` of them all.
4. **net/derive.rs `derive_with`**: the `followers` loop goes (a single's rail changes only by its own records now).
5. **wasm/crossings.rs `drawn_added_track`**: the guard keeps refusing the same pieces, reading the single's stored end
   ramp at a linked end instead of `linked_end_offs` (widening a ramped single is T-6611's).
6. **invariants.rs**: comments at the module top, `RailPoint` and the E16 line in `rails_kept` lose E16 (the sum
   `off_at - laid_at` is pushes only now; E16 is no longer forgiven by construction). In `rails_kept`, `moved_nodes`
   reads the pushes of `neighbours` as well as `edited` (both are owners the edit writes), so an end ramp the re-ease
   writes at a node only a neighbour's closing curve moved (T-6577 batch 2) is forgiven as at an edited station's
   node. This widens the check on purpose, to exactly where the re-ease may write; name it in the report.
7. **Docs.** track-rules.md: the E16 row goes. track-and-service.md (spread paragraph, last sentence): "A crossover or
   other single joined onto one track of a wider piece keeps its ends as stored; a station edit that moves that track
   eases the single's end onto it." drawn.rs module doc: the E16 clause goes.

## Depends on
- T-6577 landing 1: the re-ease runs once after batch 2 over both batches' owners; step 3 replaces its selection.
- T-6578: also edits `apply_spread_updates`; this lands after it.
- T-6551's stored joins: `linked_rail_source` reads them. On old saves the write runs in the world's first `resettle`
  (`TrackWorld::loaded`), which comes before `settle_old_joins` (wasm/saves.rs, saves below `STORED_JOINS_LEVEL`
  only). It stays there: `mend_old_cycles` needs the drawn rails before `settle_old_joins`, and that pairs only ends
  between two ports of 2+ tracks, so a single's Link pair reads the same before and after. Don't move the write later.

## Deletes
- `linked_end_offs`, `linked_offsets` (folded into `store_linked_ends`), the `followers` loop and its `moved` extension,
  the E16 row, its doc sentence. About 60 lines out, 70 in.

## Readers (search of master 3584e6e65)
```
linked_end_offs     drawn.rs:295 (owner) 236  wasm/crossings.rs:440  wasm/mend_tests.rs:821 1209 (t6098's diagnostic)
linked_offsets      drawn.rs:299 (owner) 296 315
linked_rail_source  drawn.rs:272 (owner) 301  net/derive.rs:264
node_rail           drawn.rs:312 (owner) compile.rs:534  net/spread/way.rs (holds_own_shift :275)
Rail::ends          drawn.rs:62 (owner) 109-112 (moved_to)  158  wasm/polylines.rs:187
followers           net/derive.rs:258 (owner) 266 271-272 354-356
holds_own_shift     net/spread/way.rs:275 (owner) way.rs:112 243 319  net/spread.rs:1437  world/ops.rs:371
re-ease block       world/ops.rs:363-384 (owner apply_spread_updates; moves with T-6577)
apply_batch         world/ops.rs:305 (owner, closure) 317 350 359
moved_nodes         invariants.rs:672 (owner, rails_kept) 717 719; station_owners invariants.rs:659
conns_old (pattern) net.rs:1457 (owner)  save/decode.rs:67  wasm/copy.rs:163  net/conns.rs:791
E16 text            docs/track-rules.md:85  docs/track-and-service.md:941  invariants.rs:8 423 714  drawn.rs:1-3 61 324 347
                    polylines_tests.rs:639 676 722 (test names, kept)
```
Owner after: a single's end, its own `TrackEase` records, written by its own lay, the load once, or its station's re-ease.

## What the player will see
A single track joined onto one track of a double or wider piece keeps its end when that track is deleted; before, the
end jumped to another track. A crossover inside a station's curve still meets its tracks when the station is placed,
lengthened or deleted. Old saves draw every rail exactly as before. Changelog (track, fix): "Deleting a track no longer
moves the end of a single track joined onto it". No new text.

## Not asked for
Nothing. Idea: T-6487 (reversing never moves what it joins) gets smaller: a reversed linked single keeps its stored end.

## Edit time and derived state
Faster: the `followers` scan per derive goes; drawing a single no longer reads the joined track's rail. `stale_ends`
and `meeting_pairs` read the same nodes the re-ease does today, two rails per joined pair, once before and once after
the batches. The load write is one pass over 1-track pieces,
once. No whole-world scan in a loop, no cache skipped. Derived state: none left for single track.

## Tests (fixtures: `t6518_held_saves_keep_station_pushes` in wasm/mend_tests.rs for held saves; the T-5796 crossover
scenes in wasm/polylines_tests.rs; a single linked onto one track of a double as in wasm/connect_tests.rs; `snapshot_rails`)
- **New, ignored, held saves** (`t6580_held_saves_keep_linked_ends`, beside t6518's, `-- --ignored --nocapture`): every
  held save below the level: after load, every rail at every 5 m equal to 1 mm to the decoded save drawn with E16's old
  rule (the load's helper applied, `end_ramp`); count of singles written per save printed. This is the representation
  check (0.1 mm records, shape and lengths).
- **New, failing today**: a single linked onto the outer track of a double; delete that track: the single's rail kept to
  1 mm, its end loose. Place a station whose curve pushes that track instead, then lengthen it: the single's end is
  re-eased and meets the pushed rail within 1 mm; delete the station: it meets again.
- **New**: save round trip at the new level is byte-identical; undo of the delete restores the bytes before it.
- **New**: a 2-to-4 fan-in whose lead pair doesn't meet, with a station placed whose pushes write the narrower piece:
  the lead pair is left as it was (rails kept to 1 mm, I3 clean). Laid with the tools; if the game lays no such pair
  (every lead meets), drop this test and say so.
- **Changed on purpose**: `t5796_spread_over_an_earlier_crossover_keeps_it_joined` passes `expect_drift` false, not
  true, to `assert_crossover_joined` (polylines_tests.rs:718): it asserted the crossover's stored end lies over 0.5 m
  off its pushed host, which held only while E16 drew the end live; now the station's re-ease stores it, so the drift
  is under 1 mm, as the test's two later calls already expect. The helper's doc comment loses its E16 sentence.
- **Kept**: the other T-5796 checks (polylines_tests.rs 676, 722) and I5; `t6518_held_saves_keep_station_pushes`, whose
  saved baseline now gets the linked-end records first (fixture only, asserts unchanged); `mend_tests.rs:821`'s print
  and `t6098_bastioni_last_stop_round_trips`' diagnostic (mend_tests.rs:1209) read the stored records instead
  (message text only). The rework's "mend_tests.rs:1133 changes on purpose" no longer matches a line: if a mend
  test's expectation changes, stop and report it.
- `node trainworld/checks/held-saves.mjs`: routes as pinned. **Least sure of**: node order on old saves, since
  `node_rail` of a written single now includes the joined track's push at load (compile.rs:534); and load steps before
  the first `resettle` (old loops, old passing tracks) laying track beside a linked single. Any held-save route change:
  stop and report the save and line.
- **Stop rule**: any other expectation change: stop and report the test, expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6580_held_saves_keep_linked_ends -- --ignored --nocapture
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6518_held_saves_keep_station_pushes -- --ignored --nocapture
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/held-saves.mjs
node trainworld/checks/gates.mjs --change fix
```
Budget: "Loading, memory" row's save checks only (load path changes); no figure diff in the tree, no benchmarks.

## Production files
```
trainworld/sim/src/track/drawn.rs#new_rail#node_rail#linked_end_offs#linked_offsets#linked_rail_source#store_linked_ends#track_end_offs
trainworld/sim/src/track/world/load.rs#resettle
trainworld/sim/src/track/save.rs#LINKED_ENDS_LEVEL
trainworld/sim/save-levels/T-6580.level
trainworld/sim/src/track/save/decode.rs#decode_at
trainworld/sim/src/track/net.rs#Network
trainworld/sim/src/track/net/store.rs#Network
trainworld/sim/src/track/wasm/copy.rs#paste
trainworld/sim/src/track/ends.rs#stale_ends#meeting_pairs
trainworld/sim/src/track/world/ops.rs#apply_spread_updates
trainworld/sim/src/track/net/derive.rs#derive_with
trainworld/sim/src/track/wasm/crossings.rs#drawn_added_track
trainworld/sim/src/track/invariants.rs#rails_kept#RailPoint
trainworld/sim/src/track/wasm/mend_tests.rs#t6580_held_saves_keep_linked_ends#t6518_held_saves_keep_station_pushes#t6098_bastioni_last_stop_round_trips
trainworld/sim/src/track/wasm/connect_tests.rs#t6580_a_single_keeps_its_end_when_its_track_goes#t6580_round_trip_and_undo#t6580_fan_in_leads_left_alone
trainworld/sim/src/track/wasm/polylines_tests.rs#assert_crossover_joined#t5796_spread_over_an_earlier_crossover_keeps_it_joined
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
```
(`net/store.rs` only where `Network` is built with `conns_old: false`; `wasm/copy.rs`'s function is the clip paste
that reads `conns_old`.)

## Goals, order, estimate
- T1: true for linked singles after this. T2: a deleted track takes only itself away at linked joints.
- After T-6577, T-6634 and T-6578. Runs beside T-6579; not beside T-6578 (`apply_spread_updates`). T-6334 then
  folds the track rules.
- About 95 worker min (load write and level 25, rail and derive 15, re-ease selection with its before-capture and
  `moved_nodes` 15, tests 20, runs and held saves 20). Nearest: T-6518 (load path, Astra) 181 with a rerun, T-6604 114, T-6576 118 launch to land; the rework's
  70 left out the re-ease selection. Builder: Astra.

VERDICT: simplest
