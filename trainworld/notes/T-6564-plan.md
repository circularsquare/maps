# T-6564 plan: an unbuilt branch no longer splits built track (landing 9 of 12)

Written 12-15 against master 7bb32b204 by p6564 (Opus, read-only). Design: notes/edit-independent-of-save-size-2026-12-14.md
section 2 "Planned cuts" and section 6 item 1. T-6562 (7a) is uncommitted in tree t6562; where they meet (`derive_with`,
`track_part`, stub parts) this plans against notes/T-6562-plan.md. Paths are under `trainworld/sim/src/track/`. No code changed.

## Where things stand since T-6559
- A branch off a running line's built piece is `Op::Split` (wasm/draw.rs `resolve`, End::Edge). The host's record changes,
  so `set_edge` lists it built-changed, `trains_read` is true, and the click answers first and owes train work after
  (wasm/edits.rs `run_answered`). T-6559's own test (`branch_splitting_built_track_owes_trains`) shows the trains come out
  the same after that work: all of it is renaming the piece's second half. On a trunk the work is the host's lines and every
  line sharing track with them (design section 5: about 150 of 242 on her Asia trunk). Not measured since T-6559.
- So the click's wait already matches open ground. What this task removes is the owed work after it, its undo's work
  (helps T-6560), and the hover's split (83-106 ms on North America at design time).

## Simplest model and invariant
**I-T9: a blueprint branch never changes a built piece's record or the parts trains run on. It is stored on the built piece
as a planned cut: the chainage, its junction node N, and each host track's two end ids at N. A path names a window ending at
a planned cut only where it turns onto or off the branch there; a path passing straight on names the whole part, so no
running line's path, run or capacity key changes. Construct of the branch makes the real split.**
- **Stored once, on the host's `Tracks`**, beside `eases` (which splits and joins already slice and join, and which
  `EdgeData::built_view` drops by rebuilding `Tracks` from the built records). So `set_edge` never lists the host as built-
  changed, and every edit that copies the host's tracks carries its cuts. The pairs at N (which branch track meets which
  host track) are N's conns as at any junction (net/conns.rs unchanged), naming the host's stored end ids (T-4826).
- **Windows.** A window is a part (anchor numbering unchanged) plus the two stop points it runs between, from the part's
  ends and its planned cuts, packed in the part number's spare high bits (part < 256 asserted). The whole part keeps its
  number. One helper `windows_ahead` gives the entries leaving a stop point along a part: the whole part, or a window to
  each planned cut ahead. `table_from`, `cut_from` and `cycle_starts` all use it. Windows get derived ids from the extras
  (`derive_parts`); a window ending at a planned cut is not `d_inner_to` (a junction stands there).
- **N's table.** `compile_node(N)` lists the host's tracks as two virtual ports after the branch's real ones (the host's a
  side and b side, offsets from the host rail at the cut), so moves, R84's crossing rule and badges come from the same code.
  Moves between the two host sides are dropped: the whole part carries them, which keeps one path per route. One helper
  `port_end(n, j)` maps a port index to a real piece end or a (piece, cut, side), for `table_from`, `arrive_at`,
  `end_of` and `turns_into`. N is never a turn point (no turns at N).
- **Construct** of the branch emits `Op::Split` at the cut, taking the cut's own node N (today it refuses a live node)
  and giving the halves the stored end ids, so N's conns stand. `TrackRemap::Split` maps windows onto the halves.
- **General rule for host edits:** an edit that needs N as a node of the host (a node drag at N, a crossover, flyover or
  station at N) splits there first, which is today's state; every other host edit carries the cut on the record.
- **Why nothing simpler works:**
  - Keep the split and rename every store (runs, capacity keys, timetables, train places): the design's objection.
  - One cut numbering for trains and plans (the anchor way, `recut`): the cut splits running lines' runs and capacity
    sections, so train work stays.
  - Shadow blueprint pieces over the host for planned lines: stations on the host would need copies.
  - Leave the branch unjoined until Construct: planned lines could not use it.
  - **Keep the split as it is.** Simpler, and since T-6559 the click already answers at once. Step 0 decides.

## Step 0 (before any landing): the bench
Sonnet, about 30 min, no code: on her North America save on master, in one session, time an open-ground click and a branch
off a built piece with lines on it: each click's answer, and for the branch the owed work (`settle_owed`) after it
(`src/bin/branch_bench.rs` with `TW_ADD=1`, or `artifacts/trainworld/scratch/p6562/prof.mjs`). The orchestrator weighs
the owed work's ms against the 6 hours below. If it goes ahead, landings 10 and 11 build on this model.

## Three landings (three tasks; T-6564 is 9a, the orchestrator files 9b and 9c)
**9a, T-6564: planned cuts stored, routed and constructed.** Nothing visible; tests build them with a test helper.
- tracks.rs: `PlannedCut` (s, node, per key the two end ids) and `Tracks::cuts`, kept sorted by s.
- net/edit.rs `EdgeData::built_view`: the rebuilt `Tracks` keeps no cuts (already so; assert it in the proof).
- lateral.rs `slice_lateral` and world/join.rs `joined_eases`: cuts sliced and joined with the eases. net/paths.rs
  `split_plan_in`: a split at a planned cut's chainage is that cut's.
- world/ops.rs `Op::Split` arm (takes the cut's node), `Op::DeleteEdge` arm (deleting the host drops its cuts and leaves the
  branch end loose at N; deleting the branch drops the cut and N). world/remap.rs `TrackRemap::Split` maps windows.
- derived.rs: `derive_parts` (windows), `part_nodes`, `d_inner_to`, `d_arrive_side` for windows; `windows_ahead`.
- compile.rs: `compile_node` (virtual ports), `port_end`, `table_from`, `cut_from`, `arrive_at`, `end_of`, `turns_into`.
- net/cycle.rs `cycle_starts`; net/validate.rs `turnless`; net/derive.rs `derive_with`: planned cut nodes of
  fresh pieces join `nodes` (as `stops_cut_on` does), and the proof.
- save.rs `BLOCKS` and save/blocks/late.rs: one new block written only when a cut exists, beside `LTE2`.
- wasm/links.rs `construct_ops_with_plan`: a branch built at a planned cut splits the host first.
- Proof in every sim test (cfg(test), end of `derive_with`): each planned cut's windows and N's table equal a fresh build.
**9b, new task: readers see a planned joint as the junction a split made.** (After 9a; about 120 min.)
- One accessor for a node's port count that counts a planned joint's host as two; each `node_ports[..].n` test below is
  switched to it or left with one line why. Node rows to the app take it, so trackSnap.ts:243 and snapIndex.ts:41-42 need
  no change. drawn.rs `linked_rail_source`: a branch end at a cut takes the host rail there (R5, E16). net/derive.rs
  `find_crossings`: a branch and its host at its own cut are no crossing (R10). spread siblings (R87), `priced_ends`,
  `node_flying`, `node_unusable` (R58), stub turns at N; T-6562's `track_part` joins N to its host as it joins anchors.
- Test: one scene laid twice, once with `Op::Split` and once with a planned cut at the same place: node rows, price,
  crossings, the branch's drawn rails and badges equal.
**9c, new task: the drawing tool makes planned cuts.** (After 9b; about 90 min.)
- wasm/draw.rs `resolve`: End::Edge on a built piece returns the planned-cut batch (N, host record, conns); blueprint hosts
  keep the split. The preview goes the same way. wasm/rebuild.rs `windows` and wasm/links.rs (callers of `part_nodes`):
  a planned cut ends a part for selection, as the design says. Host edits needing N split first (rule above).
- `branch_splitting_built_track_owes_trains` (wasm/tests/answer_tests.rs:812): its expected result changes, named here:
  the branch owes nothing and the running line's runs equal before. Any other changed expectation: stop and report.

## Readers, from a search (owner of each thing)
- Anchor cuts (`cuts_of`, `stops_cut_on`, `cut_at`, `at_cut`, `from_cut`, `enter_part`, `part_nodes`; owner `recut`):
  unchanged, planned cuts are a list of their own. `part_nodes`: net/cycle.rs:555, net/store.rs:1029.
  `enter_part`/`at_cut`/`from_cut`: compile.rs:415, :1051, :1062, :1084, :1100, :1119, :1207; perdir.rs:224, :233;
  shunt.rs:113, :125; stubturn.rs:146, :152, :173, :180, :262; wasm/order_table.rs:40-45; wasm/polylines.rs:563-579, :618.
  `cut_at`: net/cycle.rs:563, :1322; net/validate.rs:655. Those that walk a part's entries are 9a's; the rest see whole parts.
- `split_plan` (owner net/paths.rs `split_plan_in`): paths.rs:585, passing.rs:124, :187, wasm/crossovers.rs:670, :751,
  :888, :1264, wasm/draw.rs:42, :54, :92, wasm/edits.rs:476, wasm/flyover.rs:717, wasm/links.rs:1569, :1581, world/ops.rs:746.
- `Op::Split` producers: wasm/draw.rs:70 (9c changes it); crossovers.rs:757, :996-1060, flyover.rs:260, links.rs:1211,
  rebuild.rs:1449, :1551, loops.rs:476, edits.rs:481, bench.rs:376 stay (T-6565 owns the crossover and flyover ones).
- Port counts (9b's audit): capacity.rs:554, :749, :762, :1176; ends.rs:261; invariants.rs:546; loops.rs:147, :351, :357;
  net/conns.rs:564, :621, :783, :802, :928, :1365, :1419, :1472; net/spread/way.rs:231; net/spread.rs:1064;
  net/stations.rs:62, :408, :727, :817, :1046; net/validate.rs:638 (`turn_end`); pair_walk.rs:58; passing.rs:75, :386;
  perdir.rs:216; runs.rs:323, :339; stops.rs:70; throat.rs:112; wasm/bridges.rs:48, :134; wasm/crossovers.rs:485, :1536,
  :1885; wasm/draw.rs:83, :781, :1253, :1303; wasm/edits.rs:618, :997, :1020; wasm/kept.rs:799; wasm/links.rs:778;
  wasm/platforms.rs:104; wasm/platpic.rs:493; wasm/rebuild.rs:287, :315; wasm/route.rs:1728, :2145, :2200; wasm/saves.rs:90;
  wasm/service.rs:667; wasm/stations.rs:1497; wasm/stroke.rs:424, :436, :491; wasm/turns.rs:702; ways.rs:455;
  world/history.rs:1283. App: map/trackSnap.ts:243, map/snapIndex.ts:41-42.
- `EdgeData::built_view` (owner net/edit.rs): read only by `set_edge` (edit.rs:349-350).
- T-6562: `track_part` (net/paths.rs in t6562) and `derive_with`'s stub-part block; compile overlap only in 9a.

## Deletes
- 9a, 9b: nothing. 9c: `resolve`'s `Op::Split` for a built host and the hover's split with it.

## What the player will see
Nothing after 9a or 9b. After 9c, drawing a blueprint branch off a running line no longer reworks the trains of every line
on that track after the click: they keep running as they were, and on a busy trunk later edits no longer queue behind that
work. Hovering a branch over running track is quicker, and undoing such a branch does no train work. Constructing the branch
splits the track then, and its trains are worked out at Construct, as today. What can be drawn, the price and the look are
unchanged. No new player text. Changelog (9c, area track): "Drawing a blueprint branch off a running line no longer redoes
the trains on that line".

## Not asked for
Nothing in the build needs her answer. Ideas: unbuilt stations on built track as planned windows too (T-6566 already plans
it); a blueprint crossover as two planned cuts (T-6565).

## Edit time and derived state
- No whole-save work: windows exist only on parts with planned cuts; `windows_ahead` adds an entry per planned cut ahead;
  the proof is cfg(test). Takes out the owed train work of a branch click and its undo.
- Derived state: the windows' parts (from the host's record, in `derive_parts`) and N's table (in `compile_node`), both
  rebuilt when the host or N is derived; proved against a fresh build in every sim test.

## Track rules
Rows touched: R9 (changed), R3, R5, R10, R13, R27, R32, R58, R78, R84, R87 (code or check columns only). Added 0, removed 0.
- R9 old: "Tracks meet end to end at nodes, and a train may take only the moves stored at a node, such as either track at
  a branch." New: "Tracks meet end to end at nodes (a blueprint branch partway along built track too), and a train may take
  only the moves stored there, such as either track at a branch." Code adds `tracks.rs` `PlannedCut`, `compile.rs` `port_end`.

## Tests and done command
- 9a: copy `line_and_blueprint()` (wasm/tests/answer_tests.rs). A planned cut added under the running line owes nothing and
  `laid_afresh` holds; a planned line routed onto the branch and back has one path, the same as over a real split at the
  same place; Construct of the branch equals today's split (lines, runs, cash); save and load keep the cut; undo restores.
- 9b: the twin test above. 9c: the changed test above, and the hover equals the click (R36).
- Done (each): `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `agent_cargo.py wasm`, then
  `node trainworld/checks/boot-smoke.mjs --city nyc` and `node trainworld/checks/held-saves.mjs`, `npm run check --prefix
  trainworld/app`, `node trainworld/checks/gates.mjs --change refactor` (9c: `feature`). Budget: Trip figures, sim; 9c adds
  Edit speed: one bench, tree and master back to back, stop rule: the branch's owed work on her North America save is
  none, and the open-ground click no slower than master's in the same session.

## Estimate and builder
Astra (track). 9a about 150 min, 9b about 120, 9c about 90: about 6 hours. From T-4037 (anchor cuts into paths, the
nearest kind: 7 runs, about 480 min) and T-6551 (stored joins, +724 lines, about 170 min). The design's 120 was one
landing; the port-count readers and the windows make it three.

## Production files (9a, T-6564)
- trainworld/sim/src/track/tracks.rs#PlannedCut#Tracks
- trainworld/sim/src/track/net/edit.rs#built_view
- trainworld/sim/src/track/lateral.rs#slice_lateral, trainworld/sim/src/track/world/join.rs#joined_eases
- trainworld/sim/src/track/net/paths.rs#split_plan_in
- trainworld/sim/src/track/world/ops.rs#apply_raw, trainworld/sim/src/track/world/remap.rs#TrackRemap
- trainworld/sim/src/track/derived.rs#derive_parts#part_nodes#d_inner_to#d_arrive_side#windows_ahead
- trainworld/sim/src/track/compile.rs#compile_node#port_end#table_from#cut_from#arrive_at#end_of#turns_into
- trainworld/sim/src/track/net/cycle.rs#cycle_starts, trainworld/sim/src/track/net/validate.rs#turnless
- trainworld/sim/src/track/net/derive.rs#derive_with
- trainworld/sim/src/track/save.rs#BLOCKS, trainworld/sim/src/track/save/blocks/late.rs (new write and read pair)
- trainworld/sim/src/track/wasm/links.rs#construct_ops_with_plan
- trainworld/sim/src/track/wasm/tests/answer_tests.rs (new tests), docs/track-rules.md (R9)

VERDICT: planned cuts are the simplest model that makes the split go away, but it is three landings, not one. A simpler
course exists: keep the split, since T-6559 already answers the click first; step 0's bench decides between them.
