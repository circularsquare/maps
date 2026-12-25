# Saves and history batch: families, best first

Read from the code on master, 2026-12-24. Nothing was run. All line counts are guesses.

## 1. rates-put-back: the load saves every line's schedule and puts it back, though nothing changes it any more

- Fixes: T-7526/T-7553 (ef1ac6045) and T-7350 (f5e311155) carry it. Older ones: T-3961, T-3971, T-3972.
- Now: storing a line used to flatten its trains per hour, so load steps copy the rates first and put them back after.
  T-4690 (85116af1f, 2026-11-29) fixed the cause: `set_line` keeps the rates when only stops, path or return change
  (`LineData::same_service`). The copies stayed and new ones were added. Seven places today: `merge_old_stations`
  (`world/load.rs`), `lay_old_loops` (`loops.rs`), `lay_old_passing` (`passing.rs`), and `SavedFleet` in `wasm/mend.rs`,
  used by `mend_old_cycles`, `one_way_old_loops`, `build_old_returns` and `relay_load_lines`.
- Rule: only an edit of a line's schedule changes its schedule. Load steps put nothing back.
- Out: `SavedFleet` ~35, its four uses ~10, the three others ~18. In: ~5. Net about 60 fewer.
- Player notices: nothing.
- Breaks a naive merge: `one_way_old_loops` sets a loop to One way, and `same_service` compares that, so the rates would be
  flattened. It shows on a 0.4 save with four or five schedule rows (the `LPD1` block) whose loop only goes round one way.
  That step must keep the line's rates itself, or `same_service` must ignore One way there.
- Held today by: `slot_tests.rs` `t4690_a_path_edit_keeps_rates_by_slot` (the rule); `wasm/mend_tests.rs`, the test checking
  line 24 of a real save (`t6299_old_save_end_without_room_runs`, run by hand); `wasm/loop_way_tests.rs` `t7553_*` (trains only, three rows).
  No test covers the breaking case. First step: write it.
- Risk: low. Size: small. By grep, nothing else writes these fields between the copy and the restore.

## 2. one-load: pasting a blueprint copied in an older version repeats part of the load by hand

- Fixes: T-7381 (5a175f954), written into both places. Same cause before: T-5706 (paste skipped the station turn).
- Now: `paste` (`wasm/copy.rs`) decodes the clip as a save, then runs its own list of repairs. The load's list
  (`world/load.rs`, `wasm/saves.rs`) has steps paste lacks: `store_split_pairs`, `meet_old_joins`, `pair_met_ends`,
  `store_missing_ends`, `init_legacy_spreads`, `find_bundles`, `migrate_runs`. I did not check which of these can go wrong
  in a clip. `convert_frame` (`save/frame.rs`) holds a third, shorter list.
- Rule: one function brings an old network's track up to date. The load, paste and frame conversion all call it. Steps that
  need lines, money or free track stay in the load.
- Lives in: `save/` or `world/load.rs`. A new save level then adds its step in one place.
- Out: ~35. In: ~20. The gain is fewer missed steps, not lines.
- Player notices: a blueprint copied in an older version pastes the way the old save itself opens.
- Breaks a naive merge: order. In a save below level 94, the load must mend broken lines between dropping bad joins and
  storing the rest, because the mend needs the original joins. Paste has no mend. So the shared function needs two halves,
  or the mend passed in. Running the whole load on a clip is also wrong: it would lay free crossovers and passing loops.
- Held today by: `wasm/conns_tests.rs` `t7381_paste_beta_split_clip_keeps_directions` and the paste at
  `STORED_JOINS_LEVEL - 1` (line 324). The other two paste tests use today's level. No test pastes a real 0.4 clip.
- Risk: medium. Size: medium. After T-7661, which edits `load.rs`.

## 3. store-again: two special blocks for a stop-by-stop line without a route

- Fixes: T-7152 (847a03442), its load part only.
- Now: `settle_lines` (`world/load.rs`) has one block that stores such a line again when its stop list differs, and a second
  that stores it again when a stop has no platform side. `set_line` already does both jobs itself.
- Rule: a stop-by-stop line without a route is stored again when storing would change it.
- Out: ~25 with `has_exact_blank`. In: ~8.
- Player notices: nothing.
- Breaks a naive merge: the first block also looks for a route afterwards, and the second does not. Always looking may start
  a line that stood still in the save. I know of no real save that has one.
- Held today by: `wasm/plats_tests.rs` `t7152_tashkent_load_fills_blank_exact_stop` (run by hand on a real save),
  `wasm/exact_tests.rs` `t7152_exact_toggle_unrouted_and_stop_passed`.
- Risk: low. Size: small. Not worth its own tree; do it with the next `load.rs` job after T-7661.

## Looked at, not families

- **Load passes undoing each other**: found none that later ones undo. What repeats is code, not work: "find a route, check
  it, store it" is written out about five times in `load.rs`, and "try the edit, put it back if a running line broke" about
  five times across the load steps. Two helpers might save 40 lines.
- **Flags for old saves**: about 15 yes/no fields on the network, each one more line in four files. One small struct would
  save ~30 lines. Several flags close partway through the load, so plain "ask the save's level" would break it.
- **Moving old lines off platform tracks** (T-7194, then T-7403): two one-time steps in a needed order, sharing helpers.
- **0.4's direction rule** (T-7360): ~270 lines in `ways.rs`, needed while 0.4 saves open. Part of its walk copies today's.
- **Quote and charge** (T-6788, T-7339, T-6962): already one trial. The older price list serves only a refused Construct all.
- **Who reads which changed lines** (T-7575): three lists in `service.rs`, one per reader. One numbered list would save ~20.
- **Planned branches on built track** (T-7389, T-7405): asked about in some 60 places. A real shape, not a patch.

## Trees in flight

T-7661 removes `stop_every_pass` and rewrites the loop filling in `load.rs` and part of `one_way_old_loops`. It changes no
verdict, but families 1 and 3 touch the same lines, so all three wait for it.
