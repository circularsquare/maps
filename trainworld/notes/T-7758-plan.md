# T-7758 plan (12-28, from reading the code)

**Checked 12-28:** The check (notes/T-7758-check.md) passes the plan; its section 6 is part of the plan: `Network::fill_waiting` loses its only caller and goes.

**Differs from the task's text: the missing test it asks for can't exist.** Copying a selection (T-1447, 11-27) came after v0.4.7.4, so no 0.4 game ever wrote a blueprint clip. The oldest clips are from the betas, or from now on from the version before an update.

**Still worth doing**, because `paste` keeps its own list of the save's repairs and that list is already behind. It lacks `meet_old_joins`, `pair_met_ends`, `join_cut_singles`, `store_missing_ends`, `init_legacy_spreads`, `find_bundles` and `migrate_runs`. Every new save level's repair has to be added twice (T-7381 and T-5706 were that).

**Rule:** a clip is a save, so paste opens it as one.

**Changes**
- `wasm/saves.rs`: split `TrackApi::load` into its progress guard and a new body function. `load` posts loading steps to the page through `progress::during_load()`, and paste must not.
- `wasm/copy.rs#paste`: make a temporary `TrackApi` with the clip's origin and side of running (as `clip()` does), give it the clip's level, and run the body. Then `want_of` and `place_ids` copy from its network as now. The body converts old coordinates itself, so paste's own `convert_frame` call goes.

**Nothing becomes free:** the repairs that lay track free (`lay_old_loops`, `lay_old_passing`, `mend_old_cycles`) run only at 0.4 levels, and pasted pieces are always blueprint.

## Deletes
About 35 lines in `paste`: the calls to `store_old_side_ways`, `store_linked_ends`, `drop_cross_pairs`, `settle_old_joins`, `faces_onto_pieces`, `home_saved`, `mark_laid_crossovers`, `own_vias` and `fill_waiting`. Narrow the visibility of any that `copy.rs` alone imported. `convert_frame`'s own bundle step stays, since it writes bytes.

**Readers of paste:** `clockEdits.ts` (`pasteClip`) and `clock.worker.ts`. Neither changes.

**Player sees:** a selection copied before an update pastes the way its save opens. No strings, no track rule row. Goals untouched. Not asked for: none.

**Edit time:** one load the size of the clip per paste, nothing on other edits. No derived state.

**Tests**
1. First, and it should fail on master: take the bytes from `cut_singles_join_on_load` (`wasm/mend_tests.rs`) and paste them at `CUT_JOINED_LEVEL - 1` into an empty game. The running line's cut joint must be joined and the line pasted running, as loading gives. Add it to `t7381_paste_beta_split_clip_keeps_directions` in `wasm/conns_tests.rs`, so the count of unnamed tests doesn't rise.
2. Once by hand: `artifacts/trainworld/scratch/t7381/sg-beta105.net` (level 105, 203 lines), pasted against loaded, compared on pieces, joins and directions.
3. Full Rust tests.

**Stop rules:** stop if test 1 passes on master (then close the task). Stop if any existing paste test in `conns_tests`, `slot_tests`, `regional_water_tests`, `spread_tests` or `vias_tests` needs a new expected result.

**Estimate:** 45 min, Neon. Low priority: only clips copied before an update and not yet pasted gain. The lasting gain is one list of repairs instead of two.

VERDICT: simplest (closing is defensible too)

## Production files
- `trainworld/sim/src/track/save/migrate_runs.rs#fill_waiting`
- `trainworld/sim/src/track/wasm/copy.rs#paste`
- `trainworld/sim/src/track/wasm/saves.rs#load#open_save` (`open_save` is new; the name is the builder's)
