# T-6564 plan: a blueprint branch no longer splits built track (landing 9 of 12)

**Call made mid-build, 12-16 00:58 (orchestrator, to t6564):** Heads-up: T-6580 (tree t6580) also changes sim/src/track/save.rs (a new save level for linked ends). Keep your save.rs change to the BLOCKS entry and your .level file; don't renumber or reorder existing levels or blocks. Whichever of you lands second rebases and takes the next free level/tag.

Written 12-15 against master 7bb32b204 by p6564 (Opus, read-only); revised 12-15 for Neon's check (notes/T-6564-check.md,
its six gaps). Design: notes/edit-independent-of-save-size-2026-12-14.md section 2 "Planned cuts" and section 6 item 1.
Her 12-15: the stored cut is a **blueprint node** in docs and code (a-2026-12-15-44). Paths are under
`trainworld/sim/src/track/`. Split 12-15 for the 150-minute cap: 9a1 (T-6564) stores and saves blueprint nodes, 9a2 (new
task) routes and constructs through them. 9a2 lands after T-6562 (tree t6562, uncommitted) and starts from master with
it; 9a1 touches none of T-6562's functions. No code changed.

## Where things stand since T-6559
- A branch off a running line's built piece is `Op::Split` (wasm/draw.rs `resolve`, End::Edge): the host's record
  changes, `set_edge` lists it built-changed, and the click answers first and owes train work after (wasm/edits.rs
  `run_answered`), all of it renaming the piece's second half (`branch_splitting_built_track_owes_trains`).
- Step 0 bench (12-15, her North America save): a branch click answers in 319 ms against 211 in open ground, the split
  being the gap. So the split goes; this plan is the way.

## Simplest model and invariant
**I-T9: a blueprint branch never changes a built piece's record or the parts trains run on. It is stored on the built piece
as a blueprint node: the chainage, its node N, and each host track's two end ids at N. A path names a window ending at a
blueprint node only where it turns onto or off the branch there; a path passing straight on names the whole part, so no
running line's path, run or capacity key changes. Construct of the branch makes the real split.**
- **Stored once, on the host's `Tracks`**, a third field beside the eases. `EdgeData::built_view` rebuilds `Tracks`
  with `from_recs`, so it drops them and `set_edge` never lists the host built-changed. Every `Tracks(..)` constructor in
  tracks.rs must name the new field, so the compiler lists the copies: `keep_one`, `without`, `single_at` keep the nodes
  with end ids for kept keys only; `reversed` drops them as it drops eases. N's pairs (which branch track meets which host
  track) are N's conns as at any junction (net/conns.rs unchanged), naming the stored end ids (T-4826).
- **Windows in a path entry.** The part field keeps the anchor part in its low 8 bits and a span in its high 8:
  `from << 4 | to`, each 0 for the anchor part's own end on that side, else 1 + the blueprint node's index among its
  piece's (chainage order); span 0 is the whole part. `net::path_part` returns only the anchor part, so every anchor
  reader is unchanged and a window lies inside one anchor part; new `path_span` reads the span, `with_span` sets it,
  `with_part` clears it (each caller enters another part whole). `entry_part` asserts part < 256 and at most 15 blueprint
  nodes per piece. `PathEntry::app_order`/`from_app_order` keep the whole field, so a window never ties with its part.
- **Derived.** `derive_parts` gives each window an extra id (from the ids its piece and key own, `owned`, after its
  parts') and its own `a`/`b` nodes; `d_of(t, part field)` is the one decoder (span 0: `chains` as now; else the window's
  id), and `d_entry` calls it instead of repeating it. `DerivedEdges::bp_hosts` (N to host piece), written by
  `derive_parts` for each piece it derives, is how `compile_node(N)`, `port_end` and `track_part` find the host.
  Why derive it rather than store the host on N: one direction must be stored and the other looked up, and the host side
  is the one edits already carry. A blueprint node's chainage means something only on its host, and the host's splits
  and deletes already slice its stored records (`slice_lateral`) and give halves new piece ids. A host id stored on N
  would be a second copy that every op renumbering pieces (Split, DeleteEdge, undo) must rewrite, and a missed one
  routes through the wrong piece without failing. `bp_hosts` holds only blueprint nodes, is rewritten from the host's
  record whenever the host is derived, and is proved against a fresh build in every sim test.
  One helper `windows_ahead` gives the entries leaving a stop point along a part: the whole part, or a window to each
  blueprint node ahead. `table_from`, `cut_from` and `cycle_starts` use it.
- **N's table.** `compile_node(N)` lists the host's tracks as two virtual ports after the branch's real ones (a side and
  b side, offsets from the host rail at the node), so moves, R84's crossing rule and badges come from the same code. Moves
  between the two host sides are dropped: the whole part carries them. N holds at most `MAX_PORTS - 2` real ports
  (asserted). N is never a turn point.
- **Ports can't be misread.** `TrackEnd::port` becomes a `PortIx` (compile.rs) that cannot index `Ports`' arrays;
  `port_end(n, ix)` (a real piece end, or host piece + node + side) and `port_side(n, ix)` are the only way from it to a
  piece end or side, so the compiler finds every reader (pasted below).
- **Construct** of the branch emits `Op::Split` at the node, taking N itself (today it refuses a live node) and giving the
  halves the stored end ids, so N's conns stand. `TrackRemap::Split` maps spans by the part rule: a span ending at the
  node becomes its half's own end, one straddling it becomes two entries, spans past it shift onto the new piece.
- **Host edits (general rule).** An edit that changes the host's built record or its anchor cuts (a reshape, a join, a
  station, a split elsewhere, a way or track change) owes that train work anyway, so it makes the host's blueprint nodes
  real first; every other host edit carries them on the record. So `TrackRemap::Cut`, `Uncut` and `Join` never meet a
  span: they assert it (cfg(test)). Deleting the branch is `TrackRemap::Unplan { edge, i }`: spans naming nodes past i
  shift down one (one naming i ran over the deleted branch, whose path is broken as over any deleted piece). 9a1's and
  9a2's tests never edit a host otherwise; 9c makes the ops obey the rule where the tool can first make blueprint nodes.
- **Joins.** `Network::join_across` (net/corridor.rs, the one owner of "these two may join") and `join_within`
  (world/join.rs, as it refuses `thru`) refuse a piece holding blueprint nodes. Neither `joined_eases` changes.
- **Why nothing simpler works:** keep the split and rename every store (runs, capacity keys, timetables, train places):
  the design's objection. One cut numbering for trains and plans (`recut`): splits running lines' runs and capacity
  sections. Shadow blueprint pieces over the host: stations on the host would need copies. Leave the branch unjoined
  until Construct: planned lines could not use it. Keep the split: step 0 measured its cost.

## Four landings (9a1 is T-6564, 9a2 a new task, 9b T-6702, 9c T-6703)
Tests build blueprint nodes through `blueprint_node_ops` (wasm/draw.rs, cfg(test) until 9c: the batch 9c's `resolve`
will return, Node N, host record with the node, branch from N), so there is one way to make one. Until 9c no player
can make one, so each landing leaves master as it plays today.

**9a1, T-6564: built track stores a blueprint node without splitting.** (About 80 min.) Stored, carried, saved and
deleted; nothing routes through it yet, so N is the branch's dead end and the host runs as before.
- tracks.rs `BlueprintNode` (s, node, per key the two end ids), `Tracks`' field, kept sorted by s, and the `Tracks(..)`
  constructors (keep for kept keys, `reversed` drops). net/edit.rs `built_view` drops them (assert in a test).
- lateral.rs `slice_lateral` slices them with the eases. net/corridor.rs `join_across` and world/join.rs `join_within`
  refuse a piece holding one.
- world/ops.rs `Op::DeleteEdge` arm: host deleted, its nodes go and the branch end stays loose at N; branch deleted, its
  node goes from the host's record.
- save.rs `BLOCKS`: `LPN1` appended after `LLG1` (read after `LTE2`'s records), write and read in save/blocks/late.rs,
  written only when a blueprint node exists; `trainworld/sim/save-levels/T-6564.level`, first line "T-6564: blueprint
  nodes on built track", then `blocks: LPN1` (`every_written_block_is_listed_and_counted_in_the_level` needs it).
  (`LPC1` and `LBN1` are taken.)
- compile.rs `PortIx`, `port_end`, `port_side` over real ports only (the host variant comes in 9a2), and every reader in
  the compiled-ends block below switched to them: the compile.rs ones in full, the others with their one-line skip
  (never taken until 9a2). A refactor: tables and routes unchanged.
- Tests: adding a blueprint node under the running line owes nothing and `laid_afresh` holds; save and load keep it
  (LPN1) and a save with none writes no `LPN1` and otherwise the blocks master writes; undo restores; deleting the branch leaves the host's
  record as before; a piece holding one is not joined.
- The coordinator suggested `TrackRemap::Unplan` here; it moves to 9a2, since it renames window spans, which 9a1 has none of.

**9a2, new task: trains and Construct route through blueprint nodes.** (About 110 min; after T-6562 and 9a1.)
- net.rs `path_part`, `path_span`, `with_span`, `entry_part`, `PathEntry::app_order`/`from_app_order`.
- derived.rs as above, plus `DerivedEdges::none()` (no anchor cuts, extras or blueprint nodes) for the fast paths that
  map or measure an entry (`derive_parts`, `entry_time`, `entry_len`); the anchor-only ones (`part_nodes`, `enter_part`)
  keep `cuts.is_empty()`. `at_cut`/`from_cut`: false where the span's end on that side is a blueprint node.
  `d_inner_to`, `d_arrive_side` for windows; `bp_hosts`; `windows_ahead`. net/store.rs `path_nodes` reads a window's
  own nodes.
- compile.rs `compile_node` (virtual ports), `port_end`'s host variant, and the routing readers handle it: `table_from`,
  `cut_from`, `arrive_at`, `end_of`, `turns_into`, `end_entry`. net/cycle.rs `cycle_starts`; net/validate.rs `turnless`.
- net/paths.rs `split_plan_in`: a split at a blueprint node's chainage takes that node. world/ops.rs `Op::Split` arm
  takes the node's N; `Op::DeleteEdge` of the branch adds `TrackRemap::Unplan`. world/remap.rs: Split maps spans,
  Unplan, and the cfg(test) asserts on Cut, Uncut and Join.
- net/paths.rs `track_part` (T-6562's): a node in `bp_hosts` reaches its host, and a piece reaches its blueprint nodes,
  as anchors do (`anchor_of`, `stops_cut_on`), so T-6562's stub-turn and line-view proofs hold with a branch at N.
- net/derive.rs `derive_with`: blueprint nodes of fresh pieces join `nodes`; the proof (end of `derive_with`, the
  cfg(test) block T-6562 adds): each node's windows, `bp_hosts` and N's table equal a fresh build.
- wasm/links.rs `construct_ops_with_plan`: a branch built at a blueprint node splits the host there first.
- docs/track-rules.md R9.
- Tests: a planned line routed onto the branch and back has one path, its times equal the twin's; Construct equals the
  twin (lines, runs, cash); deleting one of two branches on a host keeps the other's planned line on its path (Unplan).
**9b, T-6702: readers see a blueprint node as the junction a split made.** (After 9a2; about 120 min.)
- One accessor for a node's port count that counts a blueprint node's host as two; each `node_ports[..].n` test below is
  switched to it or left with one line why. Node rows to the app take it, so trackSnap.ts:243 and snapIndex.ts:41-42 need
  no change. The readers 9a1 left skipping virtual ports get the junction meaning. drawn.rs `linked_rail_source` (R5,
  E16), net/derive.rs `find_crossings` (R10), spread siblings (R87), `priced_ends`, `node_flying`, `node_unusable` (R58),
  stub turns at N.
- Test: one scene laid twice, with `Op::Split` and with a blueprint node at the same place: node rows, price,
  crossings, the branch's drawn rails and badges equal.
**9c, T-6703: the drawing tool makes blueprint nodes.** (After 9b; about 90 min, more for the host-edit rule.)
- wasm/draw.rs `resolve`: End::Edge on a built piece returns `blueprint_node_ops` (cfg(test) dropped); blueprint hosts
  keep the split; the preview goes the same way. wasm/rebuild.rs `windows` and wasm/links.rs (callers of `part_nodes`):
  a blueprint node ends a part for selection. The host-edit rule above, where ops are applied (world/ops.rs).
- `branch_splitting_built_track_owes_trains` (wasm/tests/answer_tests.rs:812): its expected result changes, named here:
  the branch owes nothing and the running line's runs equal before. Any other changed expectation: stop and report.

## Readers, from a search (owner of each thing)
- Anchor cuts (owner `recut`): unchanged, blueprint nodes are a list of their own. `part_nodes`: net/cycle.rs:555
  (`hop_time`), net/store.rs:1029 (`path_nodes`, 9a2). `enter_part`/`at_cut`/`from_cut`: compile.rs:415, :1051, :1062,
  :1084, :1100, :1119, :1207; perdir.rs:224, :233; shunt.rs:113, :125; stubturn.rs:146, :152, :173, :180, :262;
  wasm/order_table.rs:40-45; wasm/polylines.rs:563-579, :618 (all see the fix in `at_cut`/`from_cut`). `cut_at`:
  net/cycle.rs:563, :1322; net/validate.rs:655.
- Fast paths (owner derived.rs): `cuts.is_empty()` at derived.rs:99 (`derive_parts`), :161 (`recut`, anchors), :182
  (`dedges_empty`, read by world/reroute.rs:265 for anchors), :204 (`part_nodes`), :216 (`enter_part`), :223
  (`at_cut`), :233 (`from_cut`), :372 (`entry_time`), :383 (`entry_len`). Part field to derived edge: derived.rs:304-309
  (`d_entry`), :324-327 (`d_of`), via :333 (`entry_d`), :339 (`table_d`), compile.rs:1052, :1068, :1075.
  Part arithmetic in remaps: world/remap.rs:158-176, :181-184.
- Compiled ends indexing `Ports` by port (owner compile.rs; switched in 9a1, the routing ones given the host variant in 9a2): compile.rs:599, :614 (`compile_node`), :877
  (`drop_moves`), :899 (`end_index`), :922, :928 (`track_moves`), :1044-1052 (`table_from`), :1150 (`port_moves`),
  :1170 (`node_move_places`), :1191-1199 (`ends_paired`), :1205 (`end_entry`), :1235 (`end_unusable`). 9a1 skips a
  virtual port in one line each, 9b gives meaning: ends.rs:130, :156 (`reached`), :173 (`end_target`), :272-293
  (`end_eases`), :388-394 (`leads_at`); net/conns.rs:1045 (`ordered_ends`), :1235-1240 (`meet_ends`);
  net/stations.rs:1655-1656 (`continues_across`); wasm/flyover.rs:494-497 (`lay_flyover`); wasm/lines.rs:1178
  (`one_way_station_tracks`), :1242-1244 (`track_steps`); net/derive.rs:650 (already guarded), :654 (`ends_seen`).
- Eases' copies (owner tracks.rs `Tracks`): split world/ops.rs:766-768, wasm/draw.rs:112-114 (`slice_lateral`); join
  world/join.rs:163, :178, net/corridor.rs:387, legacy.rs:342 (old saves hold none); others set eases on a record they
  hold (net/beside.rs:156, wasm/crossings.rs:408, wasm/route.rs:1387, world/reroute.rs:417, world/load.rs:219,
  save/blocks/late.rs:355, save/frame.rs:143, tracks.rs:376): they carry the nodes untouched.
- `split_plan` (owner net/paths.rs `split_plan_in`): paths.rs:585, passing.rs:124, :187, wasm/crossovers.rs:670, :751,
  :888, :1264, wasm/draw.rs:42, :54, :92, wasm/edits.rs:476, wasm/flyover.rs:717, wasm/links.rs:1569, :1581, world/ops.rs:746.
- `Op::Split` producers: wasm/draw.rs:70 (9c changes it); crossovers.rs:757, :996-1060, flyover.rs:260, links.rs:1211,
  rebuild.rs:1449, :1551, loops.rs:476, edits.rs:481, bench.rs:376 stay (T-6565 owns the crossover and flyover ones).
- Port counts (9b's audit): capacity.rs:554, :749, :762, :1176; ends.rs:261; invariants.rs:546; loops.rs:147, :351, :357;
  net/conns.rs:564, :621, :783, :802, :928, :1365, :1419, :1472; net/spread/way.rs:231; net/spread.rs:1064;
  net/stations.rs:62, :408, :727, :817, :1046; net/validate.rs:638; pair_walk.rs:58; passing.rs:75, :386; perdir.rs:216;
  runs.rs:323, :339; stops.rs:70; throat.rs:112; wasm/bridges.rs:48, :134; wasm/crossovers.rs:485, :1536, :1885;
  wasm/draw.rs:83, :781, :1253, :1303; wasm/edits.rs:618, :997, :1020; wasm/kept.rs:799; wasm/links.rs:778;
  wasm/platforms.rs:104; wasm/platpic.rs:493; wasm/rebuild.rs:287, :315; wasm/route.rs:1728, :2145, :2200;
  wasm/saves.rs:90; wasm/service.rs:667; wasm/stations.rs:1497; wasm/stroke.rs:424, :436, :491; wasm/turns.rs:702;
  ways.rs:455; world/history.rs:1283. App: map/trackSnap.ts:243, map/snapIndex.ts:41-42.
- `EdgeData::built_view` (owner net/edit.rs): read only by `set_edge` (edit.rs:349-350).

## What breaks if a gap is left
- No level file: `every_written_block_is_listed_and_counted_in_the_level` fails.
- A fast path left on `cuts.is_empty()`: with no anchors in the save, windows are never derived and entries time as the
  whole piece. `d_of` without the span: a window reads as part 0 or as no part.
- A port index read raw: piece 0 side 0 at N, or a panic past `MAX_PORTS`. `PortIx` makes it a compile error.
- A join or remap carrying spans silently: a planned line's window turns into a whole part. The join refusal and the
  remap asserts stop it.
- `track_part` without the hop: T-6562's proof trips when an edit reaches N but not its host.

## Deletes
- 9a1, 9a2, 9b: nothing. 9c: `resolve`'s `Op::Split` for a built host and the hover's split with it.

## What the player will see
- 9a1: nothing. Saves from this build carry a new level, so an older build refuses them, as with any new block; a save
  with no blueprint node (every save, until 9c) writes the same blocks as before.
- 9a2: nothing. Routes and figures on every save are unchanged (no save holds a blueprint node yet).
- 9b: nothing.
- After 9c, drawing a blueprint branch off a running line no longer reworks the trains of every line
on that track after the click: they keep running as they were, and on a busy trunk later edits no longer queue behind that
work. Hovering a branch over running track is quicker, and undoing such a branch does no train work. Constructing the branch
splits the track then, and its trains are worked out at Construct, as today. What can be drawn, the price and the look are
unchanged. No new player text. Changelog (9c, area track): "Drawing a blueprint branch off a running line no longer redoes
the trains on that line".

## Not asked for
Nothing in the build needs her answer. Ideas: unbuilt stations on built track as windows too (T-6566 plans it); a
blueprint crossover as two blueprint nodes (T-6565).

## Edit time and derived state
- No whole-save work: windows and `bp_hosts` hold only blueprint nodes; `windows_ahead` adds an entry per node ahead;
  `track_part`'s hop is one lookup; the proof is cfg(test). Takes out the owed train work of a branch click and its undo.
- Derived state: the windows' parts (`derive_parts`, from the host's record), `bp_hosts` (`derive_parts`), N's table
  (`compile_node`), all rebuilt when the host or N is derived; proved against a fresh build in every sim test.

## Track rules
Rows touched: R9 (changed), R3, R5, R10, R13, R27, R32, R58, R78, R84, R87 (code or check columns only). Added 0, removed 0.
- R9 old: "Tracks meet end to end at nodes, and a train may take only the moves stored at a node, such as either track at
  a branch." New (her 12-15): "Tracks meet end to end at nodes (or blueprint nodes), and a train may take only the moves
  stored at a node, such as either track at a branch." Code adds `tracks.rs` `BlueprintNode`, `compile.rs` `port_end`.

## Tests and done command
- Fixture: `line_and_blueprint()` (wasm/tests/answer_tests.rs:4) and the branch of
  `branch_splitting_built_track_owes_trains` (:812, built piece under x 2000 to 3500,1500), one copy through
  `blueprint_node_ops`, its twin through today's `add_route` split. Each landing's tests are in its block above.
  9b: the twin test above. 9c: the changed test above, and the hover equals the click (R36).
- Done, worker, the same for 9a1 and 9a2 (each checked 12-15 with `venv\Scripts\python.exe
  trainworld/tools/worker_allowlist.py "<command>" --tree t6564`: allowed for Gemini and Claude), in this order:
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `venv/Scripts/python.exe
  trainworld/tools/agent_cargo.py wasm`, `node trainworld/checks/held-saves.mjs` (it reads the tree's WASM; 9a1 touches
  the load path, and 9a2 must leave every held save's routes where they were), `npm run check --prefix trainworld/app`,
  `node trainworld/checks/gates.mjs --change refactor` (9c: `feature`). Stop rule for both: no held save's route moves,
  and no existing test's expected result changes (a change is stop and report).
- Done, orchestrator at each landing: `node trainworld/checks/boot-smoke.mjs --city nyc` (refused for workers).
- Budget: Trip figures, sim. 9c adds Edit speed: one bench, tree and master back to back; stop rule: the branch's owed
  work on her North America save is none, and the open-ground click no slower than master's in the same session.

## Estimate and builder
Astra (track). 9a1 about 80 min (a stored record with its save block, like T-6551's stored joins, about 170 min for
+724 lines, here smaller, plus the mechanical `PortIx` switch of about 20 readers). 9a2 about 110 (span decoder, windows,
virtual ports and the remap rules; T-4037, anchor cuts into paths, the nearest kind, took about 480 min over 7 runs, but
built the part machinery 9a2 reuses). 9b about 120, 9c about 90 plus the host-edit rule: about 7 hours in all.

## Production files (9a1, T-6564)
None of T-6562's functions. `derive.rs#ends_seen` and `net/edit.rs#built_view` sit in files T-6562 also edits
(`derive_with`, `set_line_with_service`), so a rebase may touch both files without conflict.
- trainworld/sim/src/track/tracks.rs#BlueprintNode#Tracks
- trainworld/sim/src/track/net/edit.rs#built_view
- trainworld/sim/src/track/lateral.rs#slice_lateral
- trainworld/sim/src/track/net/corridor.rs#join_across, trainworld/sim/src/track/world/join.rs#join_within
- trainworld/sim/src/track/world/ops.rs#apply_raw
- trainworld/sim/src/track/compile.rs#TrackEnd#PortIx#port_end#port_side#compile_node#end_index#end_of#arrive_at#track_moves#table_from#turns_into#port_moves#move_at#node_move_places#ends_paired#end_entry#end_unusable#drop_moves
- trainworld/sim/src/track/ends.rs#reached#end_target#end_eases#leads_at, trainworld/sim/src/track/net/conns.rs#ordered_ends#meet_ends
- trainworld/sim/src/track/net/stations.rs#continues_across, trainworld/sim/src/track/wasm/flyover.rs#lay_flyover
- trainworld/sim/src/track/wasm/lines.rs#one_way_station_tracks#track_steps, trainworld/sim/src/track/net/derive.rs#ends_seen
- trainworld/sim/src/track/save.rs#BLOCKS, trainworld/sim/src/track/save/blocks/late.rs#write_lpn1#read_lpn1, trainworld/sim/save-levels/T-6564.level
- trainworld/sim/src/track/wasm/draw.rs#blueprint_node_ops
- trainworld/sim/src/track/wasm/tests/answer_tests.rs (new tests)

## Production files (9a2, new task)
Both T-6562 and 9a2 change `net/derive.rs#derive_with` (T-6562: stub turns through `track_part`, line views, its
cfg(test) proof; 9a2: blueprint nodes into `nodes`, its proof in the same block) and `net/paths.rs#track_part`
(T-6562 adds it; 9a2 adds the hop). 9a2 starts after T-6562 and 9a1 land.
- trainworld/sim/src/track/net.rs#path_part#path_span#with_span#with_part#entry_part#PathEntry
- trainworld/sim/src/track/net/store.rs#path_nodes
- trainworld/sim/src/track/derived.rs#DerivedEdges#derive_parts#d_entry#d_of#entry_time#entry_len#at_cut#from_cut#d_inner_to#d_arrive_side#windows_ahead
- trainworld/sim/src/track/compile.rs#compile_node#port_end#table_from#cut_from#arrive_at#end_of#turns_into#end_entry
- trainworld/sim/src/track/net/cycle.rs#cycle_starts, trainworld/sim/src/track/net/validate.rs#turnless
- trainworld/sim/src/track/net/paths.rs#split_plan_in#track_part, trainworld/sim/src/track/net/derive.rs#derive_with
- trainworld/sim/src/track/world/ops.rs#apply_raw, trainworld/sim/src/track/world/remap.rs#TrackRemap
- trainworld/sim/src/track/wasm/links.rs#construct_ops_with_plan
- trainworld/sim/src/track/wasm/tests/answer_tests.rs (new tests), trainworld/docs/track-rules.md (R9)

VERDICT: simplest
