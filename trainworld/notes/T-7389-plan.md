# T-7389 plan: Unchecked sketches never split blueprint hosts

**Call made mid-build, 12-21 18:58 and 19:20 (orchestrator, to t7389):** (1) Check I3 may count halves cut at a blueprint node as parts of their piece, whether or not the edit itself split it; tolerance and samples unchanged, and a rail that moves on such a half must still be reported. If judging unsplit pieces trips tests that have nothing to do with this task, that part comes out and is filed on its own. (2) Add passing tracks and lengthening a loop platform stop at a blueprint node too, as R97 already says. (3) From the code review: `merge_windows` neither snaps nor merges a window across a blueprint node. (4) A double with a one-way blueprint branch in its middle made single is T-7405, not this task.

Revised after plan check (`notes/T-7389-check.md`) and readers check (`notes/T-7389-read-readers.md`). Written against tree `t7227` (`C:\Users\anita\projects\maps\.tw-trees\t7227`) and master's `docs/track-rules.md`. No goal in `GOALS.md` is made less true (no new refusal or rollback; Goal T9 is kept by stopping passing-loop windows at blueprint nodes); Goal T6 is preserved and nothing departs from what Anita asked.

## 0. Audit of each tool (by reading `t7227`)

In `t7227`, `apply_and_derive_trial` (`world/reroute.rs:9-11`) passes `split_hosts = true`, so `sketch(_, false)`, `apply_and_derive_trial`, and `trial_check` all run `apply_host_edit` (`world/ops.rs:602-653`), which appends `planned_splits` for every touched host's blueprint nodes. Every planner below unsketches and returns `[splits, more]` without `planned_splits`, so `Op::Edge` records read from the shortened host overwrite the uncut host and drop all track past the blueprint node:

- **Platform and passing tracks — REAL:** `addtrack.rs:660` (`station_add_ops`) calls `apply_and_derive_trial(Op::Batch(splits))`. `apply_host_edit` cuts the host (and outer split half) at its blueprint crossover; `add_tracks_on` (`:672`) and `meet_across` (`:752-762, :810-812`) read `net.edge_data` of the cut piece and emit `Op::Edge` back onto the uncut piece. Bulk `wasm/upgrades.rs:297` (`passing_plan`) also sketches each station with `sketch(_, false)`.
- **Rebuild — REAL:** `wasm/rebuild.rs:1531` (`on_windows`) sketches `win.splits` with `sketch(_, false)`, then `plan_edges` emits `Op::Edge` from cut pieces; `wasm/rebuild.rs:1616` (`passing_cuts`) reads `tw.net.edge_data(p)` inside `trial_check` and appends `Op::Edge` (`:1629-1631`). Kept trials (`:1237, :1279, :1306`) are **safe** for track loss: solo and group ops are built on untouched track (`:1273-1275`), `groups` keeps shared-node pieces together, and `solo_ops` keeps ends fixed.
- **Links (track removal) — REAL:** `wasm/links.rs:1290` (`plan_removal`) sketches `splits` with `sketch(_, false)`, then `post_split_removal_ops` reads `net.edge_data` of cut pieces (`:1343, :1368`) and emits `Op::Edge` (`:1381`).
- **Routes — REAL:** `wasm/route.rs:888` (`drawn_tail_merge`) sketches `splits` on a single tail piece, reads `net.edge_data` (`:923`), and emits `Op::Edge` (`:1032`) — loses track past a blueprint branch (and future T-7228 blueprint tail merges). `wasm/route.rs:1819` (`:1865, :1891`) and `:2230` have the same pattern when a drawn stroke splits a host carrying a blueprint node.
- **Stations — REAL:** `wasm/stations.rs:970, :983, :987` (`with_loops`) and `:1813` (`extend_loop_op` -> `:1824-1826`) sketch partial ops on single track with `sketch(_, false)`, read `net.edge_data` of cut pieces, and emit `Op::Edge` — loses track past a blueprint branch.
- **Safe (not track loss):** Add track's kept trials (`wasm/crossings.rs:396-400`) build every try before anything is kept (`:292-296`); `wasm/crossings.rs:649` reads only `u8` `carried_ways`; `wasm/crossings.rs:674` / `wasm/draw.rs:295` is a preview-only short ghost (commit is whole; left out of this landing).

## 1. Simplest model and invariant

**Invariant: Unchecked planning sketches never materialize blueprint nodes on hosts (`split_hosts = false`); only checked trials and commits do. Walks and loop windows that stop at junctions also stop at a host's blueprint nodes through one shared helper.**

- Why nothing simpler works: keeping `split_hosts = true` in `apply_and_derive_trial` forces every planner to either bundle `planned_splits` or remember a second sketch helper (`sketch_partial`). Flipping `apply_and_derive_trial` to `split_hosts = false` fixes all five tools (plus `upgrades`, `move_plan`, and `route` split-joins) in one place, lets us delete `sketch_partial`, and keeps checked trials (`sketch(_, true)`, `sketch_spread`, `dry_apply`, `trial_check`, `commit`) validating the real post-split network.
- `wasm/rebuild.rs` `passing_cuts` is the one caller that used a checked `trial_check` to also read `edge_data`; splitting its check (`trial_check(..., |_| ())`) from its read (`sketch(_, false)`) keeps the invariant universal.
- Once unchecked sketches stop cutting hosts, two walks that previously saw a blueprint node as a real junction must stop at blueprint nodes explicitly: `loops.rs` `station_windows` (otherwise a passing loop runs past a branch and can fail `SplitPoint` within 5 m, breaking Goal T9) and `wasm/flyover.rs` `walk` (otherwise `lay_flyover` on the `Cut::Split` fallback walks past blueprint nodes and differs from the split twin). One helper `Network::next_blueprint_node` in `net/paths.rs` owns that rule for both, and `pick_split_node` moves to `net/paths.rs` so `loop_splits` reuses the blueprint node on a snapped cut.
- **Track rules:** 0 rows added, 0 removed, 0 reworded. Only adds the new test name to `R97`'s Check column (2 -> 3 tests, under the 5-test cap).

## 2. Places that change

- `world/reroute.rs`: `apply_and_derive_trial` passes `split_hosts = false`; add `pub(super) fn apply_and_derive_checked_trial` passing `split_hosts = true` for checked sketches.
- `world/history.rs`: `sketch` calls `apply_and_derive_checked_trial` when `checked` is true and `apply_and_derive_trial` when false; `sketch_spread` calls `apply_and_derive_checked_trial`; `unsketch` calls `apply_and_derive_trial`; delete `sketch_partial`.
- `net/paths.rs`: add `pub(crate) fn next_blueprint_node(&self, e: u32, s: f64, fwd: bool) -> Option<(u32, f64)>` (nearest blueprint node on `e` strictly past `s` in direction `fwd`); move `pick_split_node` here from `wasm/rebuild.rs` as `pub(crate)`.
- `loops.rs`: `station_windows` clamps each window `(a, b)` on `e` against `next_blueprint_node` on both sides, snapping ends within `CUT_ROOM_M` to the blueprint node's chainage; `loop_splits` uses `self.net.pick_split_node` so a cut at a blueprint node reuses it instead of allocating a fresh node.
- `wasm/flyover.rs`: `walk` checks `net.next_blueprint_node(e, s, fwd)` before advancing to `end_node(e, fwd)`, capping `len` and returning `stop: Some((bp, len))` at the first blueprint node.
- `addtrack.rs`: `station_add_ops` uses `self.unsketch(inv)` instead of `apply_and_derive_trial(inv)` on rollback.
- `wasm/rebuild.rs`: remove moved `pick_split_node`; `passing_cuts` validates `ops` with `trial_check(..., |_| ())`, then reads `ds` inside `sketch(Op::Batch(ops.clone()), false)` + `unsketch`.
- `wasm/crossovers.rs`, `wasm/manual_crossover.rs`, `wasm/turns.rs`: replace the four `sketch_partial` calls (`plan_crossover_ex`, `plan_crossover_across`, `plan_manual_crossover`, `lay_plan`) with `sketch(..., false)`.
- `wasm/addtrack_tests.rs`: new test `t7389_edits_near_blueprint_node_keep_all_track` (step 1 of build: written and run first on `t7227` code, must fail before the fix).
- `docs/track-rules.md`: add `wasm/addtrack_tests.rs` `t7389_edits_near_blueprint_node_keep_all_track` to `R97`'s Check column.

## 3. Readers, from a search

- **`apply_and_derive_trial`** (owner: `world/reroute.rs`): `addtrack.rs:660`, `addtrack.rs:678`, `world/history.rs:532`, `world/history.rs:543`, `world/history.rs:550`, `world/history.rs:561`, `world/history.rs:577`, `world/history.rs:585`, `world/history.rs:590`.
- **`sketch_partial`** (owner: `world/history.rs`, deleted): `wasm/crossovers.rs:456`, `wasm/crossovers.rs:528`, `wasm/manual_crossover.rs:584`, `wasm/turns.rs:312`, `world/history.rs:633`.
- **`pick_split_node`** (owner moves from `wasm/rebuild.rs` to `net/paths.rs`): `wasm/links.rs:1271`, `wasm/rebuild.rs:46`, `wasm/rebuild.rs:1500`, `wasm/rebuild.rs:1603`, plus new caller `loops.rs:489`.
- **`sketch(_, true)`** (owner: `world/history.rs`, keeps `split_hosts = true`): `wasm/crossovers.rs:1690`, `wasm/detour.rs:110`, `wasm/flyover.rs:326`, `wasm/flyover.rs:677`, `wasm/route.rs:85`, `wasm/route.rs:113`, `wasm/route.rs:1064`.
- **`sketch(_, false)`** (owner: `world/history.rs`, now `split_hosts = false`): `wasm/crossings.rs:649`, `wasm/crossovers.rs:1179, :1199, :1256, :1413, :1761, :1787`, `wasm/draw.rs:695`, `wasm/flyover.rs:333`, `wasm/links.rs:239, :861, :897, :1290, :1415`, `wasm/mend.rs:312`, `wasm/move_plan.rs:95, :513, :675`, `wasm/onetrack.rs:202`, `wasm/platforms.rs:1193, :1358`, `wasm/rebuild.rs:1531`, `wasm/route.rs:888, :1819, :2230`, `wasm/stations.rs:668, :716, :970, :983, :987, :1610, :1813, :1832, :1846`, `wasm/turns.rs:522, :568, :729, :852, :1163, :1220, :1234, :1246, :1264`, `wasm/upgrades.rs:297` (plus tests `mend_tests.rs:249`, `offset_tests.rs:94`, `spread_tests.rs:1310, :2221, :2254, :2623, :3531`, `wedge_tests.rs:74`).
- **`trial_check` reading `edge_data`** (owner: `world/history.rs`): only `wasm/rebuild.rs:1616` (`passing_cuts`); all other `trial_check` callers (`wasm/rebuild.rs:1197, :1897`, `wasm/crossovers.rs:1143`, `wasm/stations.rs:415`) return `()`, issues, or preview stats.

## Deletes
- `TrackWorld::sketch_partial` (`trainworld/sim/src/track/world/history.rs:597`). No old path or fallback is kept.

## 5. What the player will see
Editing a station or track beside a drawn crossover or planned branch — adding a platform track or passing tracks, rebuilding a stretch between stations, removing one track of a stretch, merging a single onto a tail, or placing/lengthening a passing-loop station — keeps all existing track past the crossover or branch intact, matching track that was already split there. No new UI, text, or changelog item (pre-release fix for T-7227 before 0.5.1).

### Not asked for
None.

## 6. Edit time and derived state
- **Edit time:** ok (slightly faster — unchecked sketches skip `apply_host_edit`'s `visit` and `planned_splits`; `next_blueprint_node` scans at most `MAX_BLUEPRINT_NODES` = 15 entries on the current piece; no whole-world scan, no cache skipped; `passing_cuts` extra sketch runs only on passing-station double-to-single rebuilds).
- **Derived state:** none.

## Production files
- trainworld/sim/src/track/world/reroute.rs#apply_and_derive_trial#apply_and_derive_checked_trial (new)
- trainworld/sim/src/track/world/history.rs#sketch#sketch_spread#sketch_partial#unsketch
- trainworld/sim/src/track/net/paths.rs#next_blueprint_node (new)#pick_split_node (new)
- trainworld/sim/src/track/loops.rs#station_windows#loop_splits
- trainworld/sim/src/track/wasm/flyover.rs#walk
- trainworld/sim/src/track/addtrack.rs#station_add_ops
- trainworld/sim/src/track/wasm/rebuild.rs#pick_split_node#passing_cuts
- trainworld/sim/src/track/wasm/crossovers.rs#plan_crossover_ex#plan_crossover_across
- trainworld/sim/src/track/wasm/manual_crossover.rs#plan_manual_crossover
- trainworld/sim/src/track/wasm/turns.rs#lay_plan
- trainworld/sim/src/track/wasm/addtrack_tests.rs#t7389_edits_near_blueprint_node_keep_all_track (new)
- trainworld/docs/track-rules.md (Check column of R97 only)

## 9. Done command, tests, fixture, budget
- **First step (must fail on `t7227` before the fix):** `t7389_edits_near_blueprint_node_keep_all_track` in `wasm/addtrack_tests.rs`, copying `scenes::straight` + `draw_xo` + `split_bp_twin` + `rail_samples` from `t7227_a_cut_host_edits_as_its_split_twin`. On a built straight with a station and a drawn crossover beside it on the same host piece, prove each player edit keeps all track past the crossover and matches `split_bp_twin`'s `rail_samples` and undo/redo:
  1. Add platform track (`add_platform_track`) and Add passing tracks (`add_passing_tracks`).
  2. Rebuild a partial window (`rebuild_parts`) and rebuild double-to-single across a passing station (`passing_cuts`).
  3. Delete one track of a stretch (`delete_pick` / `remove_tracks`).
  4. On a built single with a blueprint branch: `add_station_as` (passing loop `with_loops`, including a branch about 25 m past the platform end so the loop stops cleanly at the branch without `SplitPoint`) and `drawn_tail_merge`.
  - Stop rule: if the first failing case does not reproduce in 2 runs, stop and report the shape needed. Each of the other cases must also fail before the fix (or be reported as not reproducing before the fix).
- **Done command:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "Trip figures, sim" (`--full`; no NYC figure diff needed since routing/capacity rules are unchanged; no save-load path changed so `held-saves.mjs` is not needed).

## 10. Estimate
- **Similar tasks (`notes/landings.jsonl`):** T-7334 (+134/-61), T-7353 (+60/-69), T-7345 (+30/-11).
- **Estimate:** **55-70 minutes** for one **Gemini Neon** worker (about 65 code lines changed, ~100 test lines).

VERDICT: simplest
