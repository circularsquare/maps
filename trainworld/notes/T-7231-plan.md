# T-7231 plan: an unbuilt station on built track leaves it uncut for trains (landing 11b of 12)

Written 12-20 against master 394f88bcd by p7231 (Opus, read-only). Nothing built, run or measured. Design: notes/edit-independent-of-save-size-2026-12-14.md section 2.
Paths are under `trainworld/sim/src/track/` unless they say otherwise.

**At the top**
- **Three landings: 11b1 (75 min), 11b2 (90), 11b3 (75).** T-7231 is 11b3 and keeps the goal; 11b1 and 11b2 need new ids. No save level, no old-save conversion, no limit on stations per piece, no new refusal.
- **Differs from T-6566-plan.md's sketch**, which made unbuilt stations windows of a piece like blueprint nodes. That needs wider path fields, a save level, converted planned lines and every "does this path pass station S" reader changed. This plan leaves stored paths as they are and changes what trains read.
- **No track rule wording changes. No goal gets less true.** Nothing waits for Anita.

## What makes the click slow on master (read, not measured)
1. `recut` (derived.rs) cuts every track of the piece, `derive_with` puts that built piece on `built_moved`, so `trains_read` is true.
2. `anchor_plan` renames the path of every line on the piece (`carry_lines`), one whole `Op::Line` each. `write_line_with_service` sees another path, so each running line is on `built_lines`, and `paths_changed` rebuilds the whole edge-to-line index.
3. Even with 1 and 2 gone, `services_begin` rebuilds every line on a `moved` piece (`lines_touched_with`) and the capacity around it (`cap_dirty` is true for any touched station).
4. `trains_read` also asks `lines_ending_over(anchors_covering_with(moved))`: a running line that ends near a recut piece counts.

T-6559-plan.md has the only figures: on NYC a station on built track took 28 ms to answer plus 19 ms of train work, on blueprint track 19 + 19.

## Simplest model and invariant
**I-11b: only a built station cuts track for trains. Paths are cut at every station, as today; a running line's run is its path with the two parts beside each unbuilt station put back together.**
- **Stored: nothing new.** The cut list (`DerivedEdges::cuts`) gains one bit, "its station is built", read from the station record when the cut is made.
- **Two sets of parts, one owner (`derive_parts`).** Trains' parts lie between built cuts and take their ids exactly as today (the track's own id first, then `owned`), so placing an unbuilt station changes no id, length or time a run or capacity holds. Path parts lie between all cuts.
  - A path part that equals a trains' part *is* that part, with the same id. Only where an unbuilt station lies inside a trains' part do the path parts get extra ids of their own.
  - A whole piece with only unbuilt stations stays "whole" for trains (`d_window`'s third value), so its runs equal an uncut piece's bit for bit.
- **One place joins them: `Network::train_path(path)`** (derived.rs), called by `build_run` for a running line only. Planned lines keep path parts, since they stop at unbuilt stations.
- **Its name in a path entry:** a trains' part with an unbuilt station inside has no path part number, so its entry carries a mark (one of the spare bits in `PathEntry`) beside the index. It lives only in runs: never stored on a line, saved or searched. Everywhere else the entry is today's.
- **Which stations:** every unbuilt station inside a piece (an anchor), whatever the piece, switched off or not. A piece built alone under one (R78) needs no flip. Unbuilt stations at a joint make no cut, so they are unchanged.
- **Past 15 stations on one piece: nothing happens.** The 15 limit is the path window's 4-bit field, which this plan never uses for stations. The limit stays today's 256 parts per piece (`entry_part`).
- **Old saves, save level:** paths are saved with the numbering they have now, and the built bit is on the station. Runs aren't saved. No level.
- **Why nothing simpler works:**
  - Only skip the train work and keep one numbering: runs would name parts that are now shorter, so trains would lose the track past the station.
  - Build the run on path parts and merge it afterwards: lengths are summed in another order and differ in the last bits, so `laid_afresh` fails; a shunt's length is measured per part.
  - Windows as for blueprint nodes: see the top. It would also save the renaming in 11b1, at about twice the landings and with saved data changed.

## Landings

**11b1, new task: placing a station renumbers paths in one step (75 min).** Invisible.
- world.rs `Op` gains `Op::Cut` and `Op::Uncut` (the piece, the cut's index, `before`), applied in place to each line's path and kept return by the `TrackRemap` rule that exists (`Cut`, `Uncut`). Each is the other's inverse.
- A renumbered line isn't an edited line: not on `touch.lines`, `built_lines` or `paths_changed`. Its flag is still checked, because `derive_with` checks lines on recut pieces.
- `anchor_plan` and the delete path in wasm/links.rs use them instead of `carry_lines`. The op sits after `prior` in the batch, so a line `prior` rewrites is renumbered too.
- Moving a station past another (`end_kept_op`) keeps `carry_lines`, since `trim_terminus` really edits lines there.
- Done when: placing and deleting give the same line paths as `carry_lines` did, and `touch.lines` holds no line that only passes.

**11b2, new task: trains' parts are cut only by built stations (90 min).** After 11b1. Invisible: every edit still owes what it owes today.
- **First 10 minutes, a probe:** in `build_run` under cfg(test), assert that a running line's path never stops, ends or turns at an unbuilt station, and run the full suite. **If it fires, stop and report the scene.** (`stub_walk` ends a wrong-way walk at any station; a route turning at an unbuilt one would need that cut kept.)
- derived.rs: the built bit in `recut`; both sets of parts in `derive_parts`; `train_path`; `d_of`, `d_path_entry`, `d_window`, `at_cut`, `from_cut` read a marked entry. net.rs: the mark, and `path_edge` masks it.
- Entries out of the node tables are path parts, so where one is compared with a run's next entry, compare the track, direction and start node: compile.rs `move_ok`, `turn_ok`, `cut_from`, `turns_into`; shunt.rs `shunt_span`, `steps_on_at`.
  - Stub legs and shunts need no more: `stub_walk`, `shunt_next` and `shunt_back` stop at the first station, so no valid wrong-way leg has an unbuilt station inside it.
- throat.rs `to_first_stop` counts built cuts only (it sizes a running throat).
- wasm/related.rs names a run's track by piece and part, and compares running with planned lines: name it by the trains' part for both.
- Done when: its test passes, no held save's route moves, and no existing test's expected result changes.

**11b3, T-7231, title kept: an unbuilt station on built track leaves it uncut (75 min).** After 11b2.
- net/derive.rs `derive_with`: a recut piece whose built cuts are unchanged goes on a new `Derived::plan_cut`, not on `built_moved` or `moved`. `merge_derived` (world/reroute.rs) carries it, and a piece on `moved` in either half leaves it.
- world/history.rs:
  - `lines_touched_with` adds the lines on `plan_cut` pieces that aren't running, and no others. A line that is rerouted or broken by the station is on `touch.lines` as today.
  - `services_begin`: `cap_dirty` and its nodes count built stations only, and the capacity edges leave out `plan_cut`.
  - `trains_read` needs no new case: 1, 2 and 4 above go away with their lists.
- Undo and redo of the click go through `step_local` by themselves, since `Rates::local` is now true.
- Construct sets the built bit, `recut` sees a changed built cut, and the trains are worked out then, as today.
- Done when: its test passes and the bench pair below holds.

## Readers, from a search (owner)
**The cut list** (owner `recut`):
- `cuts_of`: derived.rs:123, :141, :214, :306, :317, :326, :337, :347, :354; shunt.rs:215, :246; wasm/gap.rs:844; wasm/polylines.rs:205, :212, :1137; wasm/stations.rs:25, :1347. All read paths or places: every cut, unchanged. **throat.rs:77** is the one that sizes trains' track: built cuts.
- `stops_cut_on`: legacy.rs:397; net/derive.rs:156, :159; net/move_plan.rs:71; net/paths.rs:143; net/spread/readers.rs:75; net/stations.rs:507, :1526, :1558; wasm/gap.rs:591; wasm/kept.rs:241, :246; wasm/move_plan.rs:84, :330, :499; wasm/route_search.rs:375; ways.rs:185; world/ops.rs:1193; world/remap.rs:26; world/reroute.rs:325. They ask which stations stand on a piece: unchanged. ways.rs:185 can turn an automatic single's way; that is a real change and lands on `d.ways` as today.
- `cut_at`: net/cycle.rs:663, :1514; net/validate.rs:765; wasm/links.rs:1332; wasm/order_table.rs:40; wasm/stations.rs:1375. Searches and edits, on path parts: unchanged.
- `enter_part`, `part_nodes`, `at_cut`, `from_cut`: compile.rs:546, :1278, :1297, :1313, :1332, :1454; net/cycle.rs:661; net/propose.rs:243; net/store.rs:1044, :1046; net/validate.rs:767; perdir.rs:212, :221; shunt.rs:290, :296; stubturn.rs:218; wasm/order_table.rs:45; wasm/polylines.rs:221. Those a run reaches (compile, store, perdir, shunt) take a marked entry through derived.rs.
- `anchor_of` (about 110 places): the station's piece and chainage, from its record. Not a cut, unchanged.

**A run's parts** (owner `derive_parts`; ids stay valid, so readers by id need nothing):
- Built from a path: service/build.rs:88-91 (`build_run`, 11b2). Also wasm/polylines.rs:370 (a line with no run): stays on path parts.
- Back to a path entry (`d_path_entry`, `piece_path`), checked against a marked entry in 11b2: derived.rs:531, :562, :567, :575; capacity.rs:1236; service/build.rs:578; wasm/crossovers.rs:1294; wasm/demand.rs:201; wasm/kept.rs:351; wasm/lines.rs:889, :1787; wasm/platpic.rs:528; wasm/polylines.rs:280, :320, :1082, :1214; wasm/related.rs:40; wasm/runrows.rs:172, :184, :220; wasm/snapshot.rs:458.
- `d_of_piece` (capacity.rs:1769): follows trains' parts only.
- `run.nodes` no longer names an unbuilt station a running train passes: capacity.rs:674, :1077; overtake.rs:146-258; service/eras.rs:44, :100-112; wasm/demand.rs:190; wasm/kept.rs:347; wasm/platpic.rs:505; wasm/related.rs:15, :100, :107; wasm/service.rs:315, :650-671; wasm/snapshot.rs:502. The worker checks platpic.rs:505 and service.rs:671 first: if either lists a passing line at an unbuilt station, it reads the line's path instead, so the player sees what she sees today.

**What is touched:** `recut_only`: net/derive.rs:214, :272, :374; service/build.rs:1057; world/history.rs:1662; world/reroute.rs:655-663. `built_moved`: net/derive.rs:248, :258, :303; world/history.rs:1094; world/reroute.rs:669. `TrackRemap::anchor`/`Uncut` producers: wasm/stations.rs:1043, :1379-1380; wasm/links.rs:1334.

## What this shares with other work
- **T-7227 (blueprint crossovers): nothing to wait for and nothing structural to reuse.** Its `cut_at` in wasm/draw.rs cuts a host at blueprint nodes; ours is a different cut. Reused: the `line_and_blueprint` fixture and its test pattern (owes nothing, then Construct equals the twin). Blueprint nodes keep their windows inside path parts, and `Op::Cut` keeps `before` for them. Both add tests to answer_tests.rs.
- **Trees yet to land** (files in common, and the functions where they meet). 11b1 starts after T-7286 lands, 11b3 after T-7219, T-4484 and T-4485. The rest is a rebase at most:

| Tree | Shared files | Same function |
|---|---|---|
| t7286 | net.rs, net/store.rs, wasm/links.rs | `post_split_removal_ops` (11b1) |
| t7219 (carries t7286) | the same, and net/derive.rs | `post_split_removal_ops`, `derive_with` (11b1, 11b3) |
| t4484, t4485 | net/derive.rs, net.rs, net/edit.rs, world/history.rs, world/ops.rs | `derive_with` (11b3) |
| t7288 | wasm/stations.rs, wasm/links.rs, net.rs, net/store.rs, net/edit.rs | none found |
| t7192 | service/build.rs | none (`update_from`, ours is `build_run`) |
| t7287 | net.rs | not checked by function |
| t7294 | wasm/related.rs, net/store.rs, answer_tests.rs | not checked by function |

  Most also edit docs/track-and-service.md or docs/track-rules.md. derived.rs, compile.rs, shunt.rs, throat.rs and world/remap.rs are in none of them.

## Deletes
- 11b1: `anchor_plan`'s and the delete path's `carry_lines` calls. 11b2: none; there is no old model beside the new one, since trains' parts take over the ids runs already use. 11b3: the "recut pieces are built changes" line in `derive_with`.

## What the player will see
- 11b1, 11b2: nothing.
- 11b3: a blueprint station placed on a running line's track shows up about as fast as on empty track. The trains on that track carry on untouched, and later clicks no longer wait behind their rework. Deleting it, undo and redo are the same. At Construct the trains are worked out, as today. Price, look and what can be placed don't change.
- No new player text. Changelog (area track): "Placing a blueprint station on a running line no longer redoes the trains on that line."
- Still as today: a station that turns an automatic single track's way, one placed where a running line turns back so the line must be rerouted, and an old save's station that slides built track. Each really changes a running line.

## Not asked for
Nothing.

## Edit time, derived state, rules, goals
- **Edit time:** no whole-save scan is added. 11b1 takes out the edge-to-line index rebuild and the per-line copies; one pass over lines to find those on the piece stays, as on empty track. 11b3 takes out the train work.
- **What stays tied to the trunk:** renumbering each path on the piece (a few entries each) and checking those lines' flags. The bench decides if that matters.
- **Derived state:** the second set of parts, written only by `derive_parts` with the first and proved against a fresh build in every sim test (`laid_afresh` for runs, and the check in `derive_with`). Storing it instead would put a second copy of each station's place on the piece, which every move, split and join would have to rewrite.
- **Track rules:** rows added 0, removed 0, reworded 0. Check column only: R32 gains 11b1's test, R56 gains 11b2's, R78 gains 11b3's (each has under 5).
- **Goals:** Performance 1 gets truer, "The wait after an edit grows with what the edit touches, not with the size of the save." Still untrue after this, held by T-7227 to T-7229, T-7236 to T-7238. Track 9: no refusal added.

## Production files
- **11b1:**
  - trainworld/sim/src/track/world.rs#Op
  - trainworld/sim/src/track/world/ops.rs#apply_raw
  - trainworld/sim/src/track/world/remap.rs#TrackRemap
  - trainworld/sim/src/track/net/edit.rs#renumber_paths (new)
  - trainworld/sim/src/track/wasm/stations.rs#anchor_plan
  - trainworld/sim/src/track/wasm/links.rs#post_split_removal_ops
  - trainworld/sim/src/track/wasm/tests/answer_tests.rs, trainworld/docs/track-rules.md
- **11b2:**
  - trainworld/sim/src/track/derived.rs#DerivedEdges#Part#recut#derive_parts#train_path#d_of#d_path_entry#d_window#at_cut#from_cut#d_of_piece
  - trainworld/sim/src/track/net.rs#PathEntry#path_edge
  - trainworld/sim/src/track/net/store.rs#path_nodes
  - trainworld/sim/src/track/compile.rs#move_ok#turn_ok#cut_from#turns_into
  - trainworld/sim/src/track/shunt.rs#shunt_span#steps_on_at
  - trainworld/sim/src/track/throat.rs#to_first_stop
  - trainworld/sim/src/track/service/build.rs#build_run
  - trainworld/sim/src/track/wasm/related.rs#*
  - trainworld/sim/src/track/wasm/tests/answer_tests.rs, trainworld/docs/track-rules.md
- **11b3:**
  - trainworld/sim/src/track/net.rs#Derived
  - trainworld/sim/src/track/net/derive.rs#derive_with
  - trainworld/sim/src/track/world/history.rs#lines_touched_with#services_begin
  - trainworld/sim/src/track/world/reroute.rs#merge_derived
  - trainworld/sim/src/track/wasm/tests/answer_tests.rs, trainworld/docs/track-rules.md, trainworld/docs/architecture.md (the "applied from what they touch" paragraph), trainworld/docs/track-and-service.md (the anchor paragraph near "written in parts at the new cut")

## Tests
Fixture: `line_and_blueprint()` (wasm/tests/answer_tests.rs), a built double under a running line. If it doesn't reproduce in 2 runs, stop and report the shape needed.
- **11b1, `t7231_a_station_renumbers_paths_in_place`:** two lines pass, one of them with a kept return and one with a waypoint. Placing a station gives each the path `carry_lines` gives; no passing line is in `touch.lines`; undo, redo and delete give back equal `save()` bytes (settle owed work before each save, as T-6566's test does).
- **11b2, `t7231_trains_run_whole_past_an_unbuilt_station`:**
  1. With an unbuilt station on the trunk, the running line's runs, times and capacity equal those of the same game without it.
  2. A planned line stopping there has the stops and times it has on master (its twin: the same save on unbuilt track).
  3. A built station and an unbuilt one on the same piece, in both orders along it.
  4. A terminus on the same piece, so the turn at its end is compared too.
  5. 20 unbuilt stations on one piece, past the 15 of blueprint nodes: placed, saved, loaded, and a planned line through them all routes.
- **11b3, `t7231_station_on_running_track_owes_no_trains`:**
  1. After placing, `owes_trains()` is false and settling rebuilds no running line (`scans` count `svc.rebuilt`).
  2. The same for delete, undo and redo; a line that ends on that piece doesn't change this.
  3. Hover price equals click price (R36). After `construct_all` and `settle_owed`, routes, runs, cash and fleet equal a twin whose station was placed on the whole path (`set_answer_first(false)`).
- **Existing tests in 11b3:** a test that places a station on running track and expects owed train work, or a passing line's runs to move, would flip. A search of every `owes()` and `owes_trains()` in the tests found none that plainly does; bus_tests.rs:581 and invariants_tests.rs:490 are the two to read first. **The worker lists any that flips, old and new, and asks before changing it.** Proposed fix: owe the work by constructing the station instead.

## Done command and budget
- Each landing, in order: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `node trainworld/checks/held-saves.mjs`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change refactor` (11b3: `feature`).
- 11b3 also: one game run on its own Vite, a station placed on a running trunk, one screenshot.
- Orchestrator: `node trainworld/checks/boot-smoke.mjs --city nyc` at each landing.
- **Bench, after 11b3 (orchestrator's builder):** her North America save, a station click on a trunk against one on open ground, tree and master in the same session. Stop rule: the trunk click owes no train work, and its gap to open ground is smaller than master's in that session. If a gap a player would notice is left, it is the renumbering, and that is a new task.
- Budget row: "Trip figures, sim", plus that one bench. Figures on every save should be identical.

## Estimate and builder
Gemini Neon. Scaled from T-6710 (94 min, +412/-127, the same part machinery), T-6702 (80 min, +557/-466) and T-6566 (about 95 min, +129/-58): 11b1 75, 11b2 90, 11b3 75. 11b2 is the one that may run over: its split point is after derived.rs and `build_run`, with related.rs as a follow-up in the same tree.

## Riskiest assumption
That no running line's route turns at an unbuilt station, and that comparing entries by track, direction and start node covers every place a run meets the node tables. The probe settles the first in 10 minutes; `laid_afresh`, `check_visits` and the twin test catch the second.

VERDICT: simplest
edit time ok
derived state: a second set of track parts beside the first, both written by `derive_parts` alone
visible: as asked
