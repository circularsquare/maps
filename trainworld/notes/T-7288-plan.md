# T-7288 plan: delete the edge through-point track model

**Call made mid-build, 12-20 17:49 (orchestrator, to t7288):** Opus review: PASS (artifacts/trainworld/claude-reviews/t7288.md; fix any minor findings it lists that are real). Now run the full Rust suite (agent_cargo.py test --full), agent_cargo.py wasm, held-saves.mjs --landing --new trainworld/app/src/wasm/track, node trainworld/checks/t1898-select.mjs once, npm run check and gates.mjs --change delete, and report. Pin nothing; ask before any expected result, a loosened check or a rule changes.

**Call made mid-build, 12-20 17:59 (orchestrator, answering t7288's question 1):** Option 1: fold the pis_in skip assertion into an existing R103 test in save/tests.rs (the decode test it fits best) and delete the separate new test. No track-rules.md edit. Then rerun that test and the gates. Question: "gates.mjs --change delete refuses the new test save/tests.rs::t7288_pis_in_skips_drawn_through_points because no docs/track-rules.md row names it. R103 (save/load) already has 5 tests (the max), and two other agents (t7286, t4335) are editing docs/track-rules.md. Options: (1) fold the pis_in skip assertion into an existing R103 test in save/tests.rs (e.g. t7190_decode_clears_path_and_back_with_gone_entry or every_written_block_is_listed_and_counted_in_the_level), (2) replace one of R103s 5 listed tests in docs/track-rules.md, or (3) leave the new test as planned and let the orchestrator overri"

**Call made mid-build, 12-21 01:08 (orchestrator, to t7288):** Your finished work is being landed. I started the rebase onto master and it stopped on conflicts in: trainworld/sim/src/track/bench.rs, trainworld/sim/src/track/net/copy.rs, trainworld/sim/src/track/save/decode.rs. Settle them keeping master's changes and yours: T-7289 landed (Mercator frames; INDEX.md is generated, so take master's and regenerate if a tool does), T-7307 deleted the native benches (take a deletion of bench.rs if master deleted it) and T-6837 deleted net/copy.rs (take the deletion; move anything of yours that still matters to where master now does that job), T-7286 deleted the Left/Right join codes. Run 'node trainworld/checks/agent-tree.mjs continue t7288', grep for any reader of what you deleted that arrived with master, then your closing steps, and report with a Fate line. If the merge shows a part of your change no longer holds, stop and say which.

**Call made mid-build, 12-21 01:11 (orchestrator, answering t7288's question 1):** I deleted trainworld/sim/src/track/net/copy.rs from your tree, taking master's deletion. bench.rs and save/decode.rs are yours as resolved (bench.rs still exists on master, so keep it). Run agent-tree.mjs continue t7288 now. Question: "Resolving the rebase conflict on trainworld/sim/src/track/net/copy.rs (deleted by HEAD/master in T-6837, modified by our commit). bench.rs and save/decode.rs are resolved. To take masters deletion before running agent-tree.mjs continue t7288, trainworld/sim/src/track/net/copy.rs must be deleted from disk (otherwise stageResolved will re-add it via git add -A), and agent-tree.mjs restore fails because copy.rs is not in HEAD. Neither git rm nor Remove-Item is in my command allowlist. Should I stop so you can allow git rm / Remove-Item (or remove the file), or is there an allowed tool to delete a"

Written 12-20 against master 3bf06d38f. Paths are under `trainworld/sim/src/track/` unless they start with `app/`,
`checks/` or `bin/`. Nothing here was run.

**History check.** DECISIONS.md, notes/rule-history.md, docs/track-rules.md and GOALS.md say nothing about
through-points. ARCHIVE-to-2026-10-19.md has only T-079 and T-092, both done 10-09: T-092 reverted T-079 the same
day, and its "T-079 track loads unchanged and reshapes from its clicks" was a compatibility note. She never asked
for it. Nothing was kept on purpose, so the plan follows.

**Differs from the task text (9c).** The task says "convert into PI-corner curves". A T-079 edge already is one:
`EdgeData::pis` holds the biarc corners fitted through the clicks, with set radii, and geometry reads only `pis`
(net.rs:161-165). So the conversion is to drop the clicks on load, and the shape stays bit-identical. The other
reading (make the clicks the PIs with auto radius, as the first reshape does today) would visibly change the
track's shape on load. No new save level is needed either; see below.

## Simplest model and invariant
- **Invariant: an edge's shape is its `pis`, and nothing else is stored about it.** No second point list, no
  "editable" view that differs from `edge_data`.
- **Old saves:** the decoder still reads the drawn-through flag and points, so it stays aligned with the bytes,
  and drops them. The encoder never sets the flag again, so the bit is simply always 0 from now on. The format
  doesn't change, so no save level is needed: old builds read new saves as before, and new builds read old saves.
- **Nothing simpler:** this is the deletion itself plus one skip in the decoder. Keeping the field "for reading"
  would be the old model kept around.
- **Track rules:** 0 rows added, 0 removed (docs/track-rules.md never named through-points).

## Deletes
- `EdgeData::thru` (net.rs:161-166) and `Network::edge_thru` (net.rs:1169-1170), with every copy, clear and
  compare listed in the readers below.
- `Network::editable_edge` (net/store.rs:585-594) and `TrackApi::editable` (wasm/edits.rs:625-627). Their 7
  callers read `self.w.net.edge_data(..)` instead.
- `Unmerged::Drawn` (legacy.rs:229-230) and its refusal (legacy.rs:326-328).
- The leading "legacy" flag of `edge_pis` (wasm/edits.rs:629-633, :658). The array starts at the first PI.
  Readers change in the same landing: `app/src/map/edgeEdit.ts` `EdgePis.legacy`, `parseEdgePis`, `shape`
  initialisers, and the label branch at :224-232 (a T-079 stretch now shows its curve labels like any other).
- Every "skip a T-079 edge" guard: `free_joint`, `raise_end`, `join_within`, `extend_loop_op`, `ramp_in_at`'s
  `if d.thru.is_empty()` (it always runs now), `tight_for`'s `editable` detour, `paths.rs` split of the clicks.
- Docs: docs/track-and-service.md:32-34, the sentence "Track in a save that keeps the points it was drawn through
  (T-079) keeps its shape; its first reshape makes those points its PIs (auto radius)." goes. save.rs:31-33 is
  rewritten to say the flag's points are read and dropped. The edgeEdit.ts header comment (:6) loses its T-079
  sentence.

## Readers, from a search (`thru`, `edge_thru`, `editable`, `edge_pis` layout)
Owner of the stored state: `Network` (net/edit.rs `set_edge`). After this, there is nothing to own.
- **Field and store:** net.rs:166, :1170; net/store.rs:79 (`new`), :481 (`grow_edges`), :581 (`edge_data`),
  :585-594 (`editable_edge`); net/edit.rs:7, :26 (`built_view`), :358, :385 (`set_edge`); net/copy.rs:95, :361
  (`copy_network`, test-only file).
- **Save:** save.rs:31-33 (doc); save/encode.rs:205 (`old_body`), :222-231 (`pis_out`), :343 (`body_at`);
  save/decode.rs:212-234 (`pis_in`), :293-297 (`read_old_body`), :606-607 (`read_body`); save/frame.rs:60-62
  (`convert_frame`).
- **Edit paths:** wasm/edits.rs:513, :525 (`reshaped_inner`), :603 (`free_joint`), :625-627 (`editable`), :635,
  :640, :658 (`edge_pis`), :678 (`set_edge_level`), :963, :985, :992, :1046 (`moved_by_inner`);
  wasm/beside.rs:200 (`beside_run`); wasm/crossings.rs:849 (`double_side`); wasm/move_plan.rs:277
  (`add_point_move_plan`); net/move_plan.rs:304 (`move_plan_ops`); wasm/links.rs:328
  (`construct_ops_with_plan`); addtrack.rs:159-168 (`tight_for`); ends.rs:54 (`gained`).
- **Guards that skip T-079 edges:** wasm/bridges.rs:72 (`raise_end`); wasm/stations.rs:1604 (`extend_loop_op`);
  world/join.rs:134 (`join_within`); legacy.rs:326 (`station_merge_within`); wasm/rebuild.rs:255 (`ramp_in_at`),
  :304 (`whole_at`), :670 (`cornerless`), :839-840 (`edge_ops`), :1757 (`rebuild_changes`); net/paths.rs:714-727
  (`split_plan_in`).
- **`thru: vec![]` in EdgeData literals (35 sites, 19 files):** bin/realsave.rs (`main`), bench.rs (`synth`,
  `run`), params.rs (`line_net`, test), wasm.rs (`set_edge`), wasm/draw.rs (`push_pieces`), wasm/flyover.rs
  (`build_flyover`), wasm/crossings.rs (`double_side`), wasm/crossovers.rs (`crossover_single_data`),
  world/join.rs (`join_within`), net/edit.rs (`built_view`); tests: capacity/tests.rs, overtake/tests.rs,
  save/tests.rs, tests.rs, wasm/cycle_price_tests.rs, wasm/station_sweep_tests.rs,
  wasm/tests/platform_tests.rs, wasm/vias_tests.rs. Mechanical: the field goes.
- **Test readers of `thru`:** wasm/rebuild_tests.rs:35 (`levels`), :540.
- **`edge_pis` array readers (shift by one):** app/src/map/edgeEdit.ts:47-60, :76, :112, :231;
  wasm/lane_preview_tests.rs:85, :149; wasm/move_plan_tests.rs:49-50; wasm/ramp_speed_tests.rs:197;
  checks/t1898-select.mjs:52, :56, :211-212, :223. bin/edit_fuzz.rs:507 only calls it.
- **Not readers:** `thru` in app/src/map/terminalBays.ts, clockBays.ts and runs.rs:761 is a different word
  (through platforms), untouched.

## What an old save looks like after loading
- Every edge's `pis` are as saved, so the fitted track is bit-identical. Lines, links and figures don't move.
  held-saves.mjs checks this on her held saves.
- Such saves are rare: the clicks were written only from T-079 to T-092 (both 10-09), in TWT3, which no longer
  loads (T-1146). Only a TWT3 save resaved as TWT4 or later, with that edge never reshaped since, still has them.

## Tests
- **New, save/tests.rs:** a PI list followed by a drawn-through point list (written the old way with `W`) reads
  through `pis_in` with the flag set: it returns just the PIs, unchanged, and leaves the reader at the end of the
  bytes. `pis_in` becomes `pub(super)` for it. This is the only test of the conversion.
- **Changed:** the four Rust `edge_pis` readers and t1898-select.mjs read from index 0. lane_preview_tests:149 and
  move_plan_tests:49 expect `EDGE_PI_N` per corner with no leading slot.
- **Stop rule:** any existing test whose expected result changes (beyond the index shift above) means a guard was
  doing more than skipping T-079 edges. Stop and report it.

## Done command and fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs`
  (the load path is touched) and one run of `node trainworld/checks/t1898-select.mjs` (its reader shifts)
- `node trainworld/checks/gates.mjs --change delete`
- Fixture: none new. The decoder test writes its bytes with the save writer, as save/tests.rs:45 builds its net.
- Budget: "App logic" plus the save check. No benchmarks.

## Edit time and derived state
- **Edit time:** better, slightly. `edge_data` no longer clones a second Vec on each call. No new scans or caches.
- **Derived state:** none.

## Production files
- sim/src/track/net.rs#EdgeData#Network
- sim/src/track/net/store.rs#new#grow_edges#edge_data#editable_edge
- sim/src/track/net/edit.rs#built_view#set_edge
- sim/src/track/net/copy.rs#copy_network
- sim/src/track/net/move_plan.rs#move_plan_ops
- sim/src/track/net/paths.rs#split_plan_in
- sim/src/track/save.rs#*  (module doc only)
- sim/src/track/save/encode.rs#old_body#pis_out#body_at
- sim/src/track/save/decode.rs#pis_in#read_old_body#read_body
- sim/src/track/save/frame.rs#convert_frame
- sim/src/track/save/tests.rs (new test, one literal)
- sim/src/track/addtrack.rs#tight_for
- sim/src/track/ends.rs#gained
- sim/src/track/legacy.rs#Unmerged#station_merge_within
- sim/src/track/world/join.rs#join_within
- sim/src/track/wasm.rs#set_edge
- sim/src/track/wasm/edits.rs#reshaped_inner#free_joint#editable#edge_pis#set_edge_level#moved_by_inner
- sim/src/track/wasm/beside.rs#beside_run
- sim/src/track/wasm/crossings.rs#double_side
- sim/src/track/wasm/move_plan.rs#add_point_move_plan
- sim/src/track/wasm/links.rs#construct_ops_with_plan
- sim/src/track/wasm/bridges.rs#raise_end
- sim/src/track/wasm/stations.rs#extend_loop_op
- sim/src/track/wasm/rebuild.rs#ramp_in_at#whole_at#cornerless#edge_ops#rebuild_changes
- sim/src/track/wasm/draw.rs#push_pieces
- sim/src/track/wasm/flyover.rs#build_flyover
- sim/src/track/wasm/crossovers.rs#crossover_single_data
- sim/src/track/params.rs#line_net
- sim/src/track/bench.rs#synth#run
- sim/src/bin/realsave.rs#main
- tests, literal or index only: sim/src/track/capacity/tests.rs, overtake/tests.rs, tests.rs,
  wasm/cycle_price_tests.rs, wasm/station_sweep_tests.rs, wasm/tests/platform_tests.rs, wasm/vias_tests.rs,
  wasm/rebuild_tests.rs#levels, wasm/lane_preview_tests.rs, wasm/move_plan_tests.rs, wasm/ramp_speed_tests.rs
- app/src/map/edgeEdit.ts#EdgePis#parseEdgePis#EdgeEditor
- checks/t1898-select.mjs
- docs/track-and-service.md (one sentence)
- Overlap: edits.rs, rebuild.rs and stations.rs are busy files; the orchestrator checks open trees before launch.
  Each edit here is one or two lines, so a rebase is cheap.

## What the player will see
Nothing on any save made after 10-09. On a save that still has a stretch drawn on 10-09 and never reshaped, the
track looks the same. Selecting it to reshape shows the corners its curves really have, with their speed labels,
instead of the clicks it was drawn through. A corner drag, a station merge, raising an end, a loop extension and
the rebuild's ramp placement now treat that stretch like any other track instead of skipping it. No new text, no
changelog item (too rare and fiddly for a player to notice).

## Not asked for
None.

## Estimate
About 130 lines removed and 20 added over 30-odd files, nearly all mechanical (a field and its literals), plus one
small test, one WASM build and two checks. **About 40-50 min, Gemini Neon** (track work). Similar deletes landed in
one run each (T-5664, +58/-77; T-5661, +103/-157).

VERDICT: simplest
