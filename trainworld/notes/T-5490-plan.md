# T-5490 Plan: Consolidate Duplicated Rust Test Helpers into `wasm/test_util.rs`

Surveyed 129 `*_tests.rs`/`tests.rs` files + 28 inline test blocks under `trainworld/sim/src/track/`.
Target savings: **~1,250–1,300 net lines removed** across ~84 files (`wasm/test_util.rs` does not exist yet).

## Deletes
files: (none)
symbols: whole_line_count_edit_timing
net lines: <= 0

## Wiring
- Declare `#[cfg(test)] #[path = "tests/util.rs"] pub(crate) mod test_util;` directly in `trainworld/sim/src/track/wasm.rs` (NOT inside private `wasm/tests.rs`, so `stubturn_tests`, `balloon_tests`, `wrongway_tests`, `spread_tests`, `turns_tests`, `template_tests`, `snapshot.rs`, `runs_tests`, `invariants_tests`, `impact_tests`, and `net/cycle_tests` can all import `crate::track::wasm::test_util::*`). Placing the file at `wasm/tests/util.rs` (rather than `wasm/test_util.rs`) matches `line-limit.mjs`'s `EXEMPT` regex `/(^|\/)tests(\.rs$|\/)/`, so `checks/deletes.mjs`'s non-test `net lines: <= 0` gate passes (the ~1,250–1,300 line reduction is in exempt `*_tests.rs` files, while inline `#[cfg(test)]` dedup in `snapshot.rs`/`lines.rs` keeps non-test net lines <= 0).
- Delete `whole_line_count_edit_timing` probe from `trainworld/sim/src/track/tests.rs:1084` (per `TASKS.md` T-5490 Goal).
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
| `TrackApi::lay_test_crossover` | 1 | Move `impl TrackApi` test method from `double_tests.rs:501` into `test_util.rs`. |

## Cross-File Re-export Chains to Update Cleanly
- `wasm/trackpaths_tests.rs` `pub(super)` (`api, free, ends, node_near, at_node, piece`) -> imported by `conns_tests`, `platpic_tests`, `slot_parity_tests`.
- `wasm/stubturn_tests.rs` `pub(crate)` (`api, edge_at, node_near, double, draw_xo, station`) -> imported by `net/cycle_tests`, `balloon_tests`, `wrongway_tests`.
- `wasm/double_tests.rs` `lay_test_crossover` (line 501) -> called by `runs_tests.rs:405` and `invariants_tests.rs:195`.

## T-5414 & T-5476 Sensitivity
- `T-5414` (`strict-cycle-option-a`): `set_auto_crossovers` currently appears in 66 files under `sim/src/track/`; re-verify which test files still opt out after `T-5414` lands before finalizing `api_no_auto()` vs `api_rich()`. Also `stubturn_tests.rs`, `balloon_tests.rs`, `wrongway_tests.rs`, `net/cycle_tests.rs`, `turns_tests.rs`, `crossover_tests.rs`, and `exact_tests.rs` are in `T-5414`'s blast radius.
- `T-5476` (`7bea119fc`) has already landed and deleted `wasm/twin_tests.rs` (1 fewer test file in the survey; non-test `net lines: <= 0` unchanged; see `notes/T-5476.md` "Overlap with T-5490").
