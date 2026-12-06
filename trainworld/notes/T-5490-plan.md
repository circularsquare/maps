# T-5490 Plan: Consolidate Duplicated Rust Test Helpers into `wasm/test_util.rs`

Surveyed 129 `*_tests.rs`/`tests.rs` files + 28 inline test blocks under `trainworld/sim/src/track/`.
Target savings: **~1,250–1,300 net lines removed** across ~84 files (`wasm/test_util.rs` does not exist yet).

## Deletes
files: (none)
symbols: whole_line_count_edit_timing
net lines: <= 0

## Wiring
- Declare `#[cfg(test)] #[path = "tests/util.rs"] pub(crate) mod test_util;` directly in `trainworld/sim/src/track/wasm.rs`, beside `mod tests;` (`:721` post-T-5414), not in the module list where T-5414 added `pub(crate) mod mend;` (`:479`) (NOT inside private `wasm/tests.rs`, so `stubturn_tests`, `balloon_tests`, `wrongway_tests`, `spread_tests`, `turns_tests`, `template_tests`, `snapshot.rs`, `runs_tests`, `invariants_tests`, `impact_tests`, and `net/cycle_tests` can all import `crate::track::wasm::test_util::*`). Placing the file at `wasm/tests/util.rs` (rather than `wasm/test_util.rs`) matches `line-limit.mjs`'s `EXEMPT` regex `/(^|\/)tests(\.rs$|\/)/`, so `checks/deletes.mjs`'s non-test `net lines: <= 0` gate passes (the ~1,250–1,300 line reduction is in exempt `*_tests.rs` files, while inline `#[cfg(test)]` dedup in `snapshot.rs`/`lines.rs` keeps non-test net lines <= 0).
- Delete `whole_line_count_edit_timing` probe from `trainworld/sim/src/track/tests.rs:1105` (`:1084` before T-5414) (per `TASKS.md` T-5490 Goal).
- In `wasm/tests.rs`, replace duplicate `api`/`free`/`live_edges` with `pub(super) use super::test_util::*;` (careful with `wasm/tests/*.rs` shadowing).

## Core Helpers to Consolidate
| Helper | Copies | Notes / Variants |
|---|---:|---|
| `api` | 61 | Do NOT collapse defaults blindly! Provide `api()` (`TrackApi::new(-73.985, 40.758, true)`), `api_rich()` (`+ cash(1e9)`), `api_no_auto()` (`+ set_auto_crossovers(false) + cash(1e9)`), `api_hand(right_hand)` / `api_with(...)`. |
| `free(x, y)` | 35 | 32 identical `[0.0, 0.0, x, y, 0.0]`; leave `base(a)`-relative `water_gap_tests` and 4-arg `quad_piece_tests` alone. |
| `ends(a, b)` | 27 | 24 identical `[f64; 5]` pair concat; leave 3 `base(a)`-relative files (`bridge_tests`, `ramp_tests`, `ramp_speed_tests`) alone. |
| `node_near(a, x, y)` | 24 | 18 identical `(a, x, y)` + 3 `(a, x)` (`y = 0.0`, add `node_near_x`). Trap: `anchor_tests` filters `node_ports[k].n > 0`! |
| `live(a)` (`alive`/`live_edges`/`pieces`) | 20 | 19 identical live edge Vec. Trap: `trackflip_tests::alive` returns `usize` node count — don't replace blindly! |
| `at_node(a, n)` | 16 | 100% identical across all 16 `wasm` files. |
| `line(a, stops)` | 15 | 10 identical `(4, 2, 0, 30.0, 180.0, 0, 0, "L"/"Line")`. |
| `on(e, x, y)` / `on_edge(a, x, y)` | 12 | 5 identical `on(e, x, y)` + 5 identical `on_edge(a, x, y)` via `project`/`pos_at`. |
| `edge_near(a, x, y)` / `edge_at` / `edge_over` | 14 | Keep `stubturn_tests`/`turns_tests` `edge_tracks >= 2` filter distinct (`double_at`). |
| `piece(a, m, n)` | 10 | 5 identical `(a, m, n)` + 2 `(a, m, n, tracks)`. |
| `singles(a)` / `base(a)` / `runs(a, l)` / `stops(a, l)` / `end_station` | 26 | Clean identical groups (`base` 5, `singles -> Vec<u32>` 6, `runs -> bool` 4, `stops` 4, `end_station` 3). |
| `TrackApi::lay_test_crossover` | 1 | Move `impl TrackApi` test method from `double_tests.rs:510` (post-T-5414) into `test_util.rs`. |

`wasm/mend_tests.rs` (new in T-5414) adds one more copy each of `api` (the `api_rich` shape: `new(-73.985, 40.758, true)` + `cash(1e9)`), `free`, `node_near`; its `edges` (live count -> `usize`), `double_at`, `old_line`, and the `gunzip`/`inflate`/`save_net` save reader are unique: leave them.

## Cross-File Re-export Chains to Update Cleanly
- `wasm/trackpaths_tests.rs` `pub(super)` (`api, at_node, chain, ends, free, lay, node_near, piece`) -> imported by `conns_tests.rs:5`, `platpic_tests.rs:355,429,466,481`, `slot_parity_tests.rs:25`.
- `wasm/stubturn_tests.rs` `pub(crate)` (`api, continuous, cycle, cycle_back, double, draw_xo, edge_at, node_near, station, wrong_way`) -> imported by `net/cycle_tests.rs:5`, `balloon_tests.rs:5`, `wrongway_tests.rs:5`. Only `api`, `edge_at`, `node_near` are generic; the rest are stub-turn fixtures and stay.
- `wasm/double_tests.rs` `lay_test_crossover` (`:510`) -> called by `runs_tests.rs:403` and `invariants_tests.rs:195`.
- (T-5414) `wasm/mend.rs:163-164` `#[path = "mend_tests.rs"] pub(crate) mod mend_tests;` exports `old_line` -> `turns_tests.rs:49`. Fixture, not a generic helper: keep.

## T-5414 & T-5476 Sensitivity
Reconciled 2026-12-06 against `artifacts/trainworld/gemini/t5414-diff.patch`, `t5414-review.md` and the live `strict-cycle-option-a` tree (still taking review fixes, so re-grep every line number at launch).
- **Order:** T-5414 edits ~60 of the test files this plan touches (`wasm/*_tests.rs`, `wasm/tests/*.rs`, `world/impact_tests.rs`, `runs_tests.rs`, `tests.rs`, `merc_tests.rs`, `gap_pass_tests.rs`, ...). T-5490 starts only after T-5414 lands on master, from a fresh survey.
- **New test default:** T-5414 flips `#[cfg(test)] auto_turnbacks` to `true` in `TrackApi::new` (`wasm.rs:383`). 18 tests opt out with `a.auto_turnbacks = false` (8 files: `crossover_tests` 6, `world/impact_tests` 4, `exact_tests` 2, `oneleg_tests` 2, `addtrack_tests`, `lines.rs`, `mend_tests`, `perdir_tests`), mostly right after `set_auto_crossovers(false)`. Keep `api_no_auto()` = crossovers off + `cash(1e9)` only and leave the 18 `auto_turnbacks = false` lines explicit. Folding them into the helper would turn turnbacks off in tests that rely on them now.
- **Opt-out count:** `set_auto_crossovers(false)` is 87 calls in 58 files post-T-5414 (master: 94 in 60). It is gone from `demand.rs` (5), `flip_tests`, `tests/route_tests` (2) and one `t1071_tests` call, and new in `mend_tests` (2). Any `set_auto_crossovers(` appears in 68 files. T-5414 did **not** make the opt-outs unnecessary. Dropping one changes what that test builds, so drop it only where the test passes unchanged, file by file.
- **Review items in files this plan edits:** do not dedup `wasm/tests/fleet_tests.rs`, `wasm/tracksel_tests.rs` or `nudge/tests.rs` until T-5414's review FAILs there are settled. Status in the T-5414 tree right now: the `fleet_tests.rs:284` silent skip is still there. The `tracksel_tests.rs:96` weakened `assert_eq!(line_broken, check_line.is_err())` is still there. `nudge/tests.rs:106` now has a per-line `deps(&back, l, 0) == deps(&w, l, 0)`; confirm that restores the deleted check. Stale tolerance comments at `merc_tests.rs:109,120` are T-5414's to fix.
- **Moved symbols:** `CycleInput` (with `route_edit`) moves from `wasm/turns.rs` to `net/cycle.rs:30` and is re-exported via `net.rs:1661` / `wasm/turns.rs:11`. Helpers that build a `CycleInput` import it from `crate::track::net`. `OwnedCycle` in `world/impact.rs` is deleted (now `CycleInput::filled`).
- `T-5476` (`7bea119fc`) has already landed and deleted `wasm/twin_tests.rs` (1 fewer test file in the survey; non-test `net lines: <= 0` unchanged; see `notes/T-5476.md` "Overlap with T-5490").

## Fable Corrections (2026-12-06)
From Fable's execution blueprint (`artifacts/trainworld/claude-reviews/t5490-fable-plan.md`). These override the sections above:
1. **No cross-test thread-local leak:** libtest runs every test on its own new thread, so `ON`, `NOTED`, and `PREVIEW` never leak across tests. Instead of `before_with(.., force)` plumbing, change `invariants.rs:39` to `Cell::new(cfg!(test))` (0 added decisions). `off_keeps_nothing` and `set_on(false)` still work.
2. **`#[path]` in `wasm.rs` resolves from `track/`, not `track/wasm/`:** declare `#[cfg(test)] #[path = "wasm/tests/util.rs"] pub(crate) mod test_util;` beside `mod tests;` at `wasm.rs:720-721` (NOT `#[path = "tests/util.rs"]`, which fails with E0583).
3. **Keep test-only code out of gated files:** `history.rs`, `world.rs`, `load.rs`, `invariants.rs`, and `bench.rs` count toward `branch-delta.mjs` and `deletes.mjs` (`net lines: <= 0`). Put `impl Drop for TrackWorld`, `test_noted_clean`, `test_lines_clean`, and `allow_invariant_breaks` in `track/invariants_tests.rs` (exempt `#[cfg(test)]`). Gated files get only the field (`world.rs:322`), its initializer (`world/load.rs:17`), the two one-line calls (`history.rs:964, 1017-1019`), `std::mem::replace` in `bench.rs:221` (avoids E0509 once `Drop` exists), and the `Preview` world key (target: `<= +1` non-test decision).
4. **Key `Preview` by world address and clear on drop:** add `world: usize` to `Preview` and `EditProbe` (`before(net, op, trial, rev, world)`; `after` checks `p.world == self.world`). `apply_checked_inner` passes `self as *const TrackWorld as usize`; direct calls in `invariants_tests.rs:140, 143, 160, 180, 251, 278` pass `0`. Add `#[cfg(test)] pub(crate) fn forget_preview()` in `invariants.rs` and call it first in `TrackWorld::drop` so a reused stack address cannot match a stale preview.
5. **`t5466_tests.rs` trips inside its own test:** reading dead ids at `:39-40` records I0 in `NOTED`, and the `catch_unwind` queries at `:54-67` can run trials whose per-edit check panics inside `catch_unwind`. Fix: add `a.allow_invariant_breaks();` after `:11`, and `let _ = crate::track::invariants::take_noted();` at the end.
6. **`i2_catches_a_stop_where_no_train_stands` has two live worlds:** `t` is shadowed at `invariants_tests.rs:84` (not dropped), so opt out both worlds (`:73` and `:84`).
- **Step 3 Bucket A `## Deletes` expansion:** when executing Step 3, expand `## Deletes` above to `symbols: whole_line_count_edit_timing, old_crossover_keeps_its_figures, t5244_build_pending_line_enforces_stops_at_side_on_two_track, t5394_exact_crossovers_per_run_invariant, t4034_write_fixture, oneleg_probe, t798_real_save_has_no_loops, bundles_found_on_saves` and `files: trainworld/sim/src/track/wasm/old_crossover.save` (`net lines: <= 0` unchanged), and update `docs/track-and-service.md:615`.
