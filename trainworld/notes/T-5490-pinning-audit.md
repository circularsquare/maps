# T-5490 Pinning & Forbidden-Layout Audit (Post-T-5414)

Read-only audit of `trainworld/sim/src/track/` against `notes/T-5490-i14-plan.md`, `notes/T-5490-plan.md`, `notes/rust-test-trim-2026-12-03.md`, and `docs/track-rules.md` at `HEAD` (`2d4d74a89`, post-T-5414 / T-5476 / T-5466). No Rust/TS files were modified.

---

## 1. Post-T-5414 Verification of `notes/T-5490-plan.md`

`notes/T-5490-plan.md` still matches `master` structurally (`wasm/tests/util.rs` does not exist; `wasm.rs` anchors at `:383` `auto_turnbacks: true`, `:479` `pub(crate) mod mend;`, `:721` `mod tests;`; all 4 cross-file re-export chains in `trackpaths_tests.rs`, `stubturn_tests.rs`, `double_tests.rs:510` `lay_test_crossover`, and `mend.rs:163-164` match verbatim). Counts and drifts to account for when launching `T-5490`:

| Item | `T-5490-plan.md` | Live `master` (`2d4d74a89`) | Delta / Action |
|---|---|---|---|
| Test files under `sim/src/track/` | 129 `*_tests.rs`/`tests.rs` + 28 inline | **130** `*_tests.rs`/`tests.rs` + **30** inline (160 total) | `twin_tests.rs` gone (T-5476); `mend_tests.rs` (T-5414) + `t5466_tests.rs` (T-5466) added |
| `fn api(` copies | 61 | **64** | +3 (`invariants_tests.rs`, `runs_tests.rs`, `mend_tests.rs`); `t5466_tests.rs` also inlines `api_rich()` |
| `fn free(` copies | 35 (32 identical) | **36** (**34** identical) | Still exclude `water_gap_tests.rs` (`base(a)`-relative) and `quad_piece_tests.rs` (4-arg) |
| `fn ends(` / `node_near(` / `at_node(` | 27 / 24 / 16 | **27** (24 identical) / **25** / **16** | Matches; `mend_tests.rs` added 1 `node_near` |
| `set_auto_crossovers(false)` | 87 calls in 58 files | **87 calls in 58 files** | Exact match |
| `auto_turnbacks = false` | 18 calls in 8 files | **7 calls in 4 files** | **Major drift:** only `exact_tests.rs:1904`, `mend_tests.rs:102`, `perdir_tests.rs:348`, `world/impact_tests.rs:119,147,539,602` remain |
| Redundant `auto_turnbacks = true` | Not listed | **11 calls in 5 files** | Safe to delete (`TrackApi::new` defaults `true` at `wasm.rs:383`): `addtrack_tests.rs:92`, `crossover_tests.rs:261,1338,1353,1379,1403,1428`, `exact_tests.rs:207`, `lines.rs:1535`, `oneleg_tests.rs:622,835` |
| `crossover_tests.rs` ladder pins | ~37 (`t4798`, `t3975`, `t5049`) in `rust-test-trim` | **Already deleted** | Down from 71 tests / 3,389 lines to ~38 tests / 2,216 lines |
| T-5414 review items (`plan.md:45`) | 4 flagged | 1 fixed, 2 still open, 1 benign | `nudge/tests.rs:106` fixed; `tracksel_tests.rs:96` still weakened; `merc_tests.rs:109,120` still has stale 10 m grid comments; `fleet_tests.rs:271-274` only skips if optional `lon_real.twt2` is missing |

---

## 2. Bucket A — Safe to DELETE in `T-5490`

Per Call 4 (**delete, never loosen**), these tests/probes only pin timing dumps, hardcoded float/path-index figures, `build_pending_line` / `set_auto_crossovers(false)` legacy offer behavior, or obsolete one-off ticket probes already covered by `docs/track-rules.md` / I1–I4:

| File | Test / Symbol | Lines (~removed) | Why Delete | Covered By (`docs/track-rules.md` / Inv) |
|---|---|---:|---|---|
| `trainworld/sim/src/track/tests.rs` | `whole_line_count_edit_timing` | `1103–1124` (~22) | `#[ignore]` native timing probe; explicit `T-5490` delete target | — (non-invariant perf probe) |
| `trainworld/sim/src/track/wasm/crossover_tests.rs` | `old_crossover_keeps_its_figures` | `14–37` (~24) | Only test in `sim/src/track/` pinning 16-digit float literals (`8.665577164823741`, `675.5323010660782`) + raw `path.len() == 7` / `path[3]` index (already had to be patched for T-5414). Also check if `wasm/old_crossover.save` has any other reader before deleting the fixture file. | R13, I1 (plus `save/tests.rs` for save round-trips) |
| `trainworld/sim/src/track/wasm/plats_tests.rs` | `t5244_build_pending_line_enforces_stops_at_side_on_two_track` | `591–710` (~120) | Directly tests `build_pending_line` crossover-offer refusal on 2-track stations (`T-5472` deletes `build_pending_line`) | R22, R24, I2 |
| `trainworld/sim/src/track/wasm/exact_tests.rs` | `t5394_exact_crossovers_per_run_invariant` | `2148–2271` (~124) | Calls `set_auto_crossovers(false)` ×2, `route_exact_hops` ×2, `Arrived::None` ×2, and pins `build_pending_line` offer behavior | R18, R22, R24, D1, I1, I2 |
| `trainworld/sim/src/track/wasm/trackdraw_tests.rs` | `t4034_write_fixture` | `122–128` (~7) | `#[ignore]` fixture writer ("no tool lays four tracks yet"); obsolete | R1, R2 |
| `trainworld/sim/src/track/wasm/oneleg_tests.rs` | `oneleg_probe` | `870–904` (~35) | `#[ignore]` T-3565 stdout dump probe (zero assertions) | — (diagnostic probe) |
| `trainworld/sim/src/track/tests.rs` | `t798_real_save_has_no_loops` | `2514–2524` (~11) | `#[ignore]` one-off T-798 pre-migration save check | R18, E4 |
| `trainworld/sim/src/track/wasm/bundle_tests.rs` | `bundles_found_on_saves` | `162–189` (~28) | `#[ignore]` one-off T-3949 legacy bundle timing/dump probe | R1 |
| 5 files (see §1) | 11 redundant `auto_turnbacks = true;` lines | (~11) | Already default in `TrackApi::new` (`wasm.rs:383`) | D1, R27 |

**Bucket A total:** ~**382 lines** removed (8 tests/probes + 11 redundant assignments).

**Note on `set_auto_crossovers(false)` (87 calls / 58 files):** Do **not** bulk-delete files that set `set_auto_crossovers(false)` in their `fn api()` helper (~30 files) or in bare-routing / impact tests (`stubturn_tests.rs` tests R27, `world/impact_tests.rs` tests R32–R34, `mend_tests.rs` tests legacy load-mend). Instead, per `T-5490-plan.md`, drop `set_auto_crossovers(false)` file-by-file where tests pass unchanged with `api_rich()`, and delete any individual test whose only purpose is asserting a forbidden no-turnback layout once I1–I4 are on.

---

## 3. Bucket B — Likely to Trip I0–I4 When `TrackWorld::invariants = true` Flips On

### 3.1 New High-Priority Catch: Thread-Local I0 Leak (Not in `T-5490-i14-plan.md`)
- **`trainworld/sim/src/track/wasm/t5466_tests.rs:9–69` (`track_click_queries_on_stale_runs_do_not_panic`):**
  Calls `net.d_window(d)` and `net.d_time(d)` on dead derived IDs (`:39–40`), which pushes `I0` breaks into the thread-local `invariants::NOTED` buffer and **never calls `invariants::take_noted()`**. Its own `Drop` returns early (`a.owes() == true`), so the stale `I0` breaks remain in `NOTED` and will panic the **next unrelated test** that runs a checked edit on the same OS thread.
  - **Fix:** Call `let _ = crate::track::invariants::take_noted();` at the end of `t5466_tests::track_click_queries_on_stale_runs_do_not_panic` (or also drain `NOTED` inside `EditProbe::before_with`? No — draining in `before_with` would hide I0 reads during queries between edits; draining in `t5466_tests` is the right fix).

### 3.2 Intentional Negative / Legacy-Corrupt-Save Tests (Add `allow_invariant_breaks()`)
These deliberately corrupt `w.net` via `set_line`/`set_edge`/`line_back` to test invariant detection or legacy save repair, and will trip `TrackWorld::drop` (`line_breaks`) unless opted out:

1. `trainworld/sim/src/track/invariants_tests.rs:51` — `i1_catches_a_gap_in_the_cycle` (`t.w.net.set_line` at `:64` drops a path entry).
2. `trainworld/sim/src/track/invariants_tests.rs:72` — `i2_catches_a_stop_where_no_train_stands` (`t.w.net.set_line` at `:76` and `:90` on **two separate `TrackApi` instances** — opt out both).
3. `trainworld/sim/src/track/invariants_tests.rs:223` — `i1_catches_a_dead_piece_in_a_path` (`t.w.net.set_edge(dead, None)` at `:227`).
4. `trainworld/sim/src/track/wasm/oneleg_tests.rs:618` — `t3651_side_platforms_beside_passing_tracks` (`:649–652` overwrites `d.stops`/`d.path` on `a` via `set_line` to synthesize a pre-rule save before `b.load(&a.save())` -> `a` drops with corrupt line).
5. `trainworld/sim/src/track/wasm/oneleg_tests.rs:1088` — `t5420_load_repair_leaves_unrelated_unjoined_line` (`:1094` sets `line_back[u] = None` and `:1102` writes swapped `runs` via `set_line` on `a` before `b.load(&a.save())` -> `a` drops with broken `r` and unjoined `u`).
6. `trainworld/sim/src/track/wasm/stop_pass_tests.rs:201` — `a_save_whose_loop_passes_its_stops_loads_stopping_there` (`:208–210` removes intermediate stops from `d.stops` via `set_line` while keeping the old path before `c.load(&bytes)` -> `a` drops with I2 mismatch).

### 3.3 Half-Wired Synthetic Fixtures Bypassing Ops (Migrate Fixture or Opt Out)
1. **`trainworld/sim/src/track/world/impact_tests.rs:344` (`t5417_split_back_vias`):**
   Lines `:358–359` inject a disconnected edge (`e_other` at `y = 1000.0`) into `a.w.net.line_back[lb]` via `set_line` + direct `line_back` mutation while `lb` runs on `y = 0.0` and remains `!line_broken`. Guaranteed **I1 + I2** failure on `Drop`. Fix by adding `a.allow_invariant_breaks()` (it only tests `apply_raw(Op::Split)` remapping run-1 `vias`) or connecting `e_other` as a real detour.
2. **`trainworld/sim/src/track/world/impact_tests.rs:116` (`t5417_no_back_watch_reach`):**
   Line `:134` directly sets `a.w.net.line_back[lc as usize] = None` on a line using single-track stubs at both ends. If `back_path(lc)` returns `None` (no partner for single-track stubs), `cycle_gap` will trip **I1** on `Drop`. Either opt out `a` or verify whether `lc` should use a valid return.

### 3.4 Verified-Safe Direct `net.set_*` Callers (Will NOT Trip `Drop`)
Checked against `Network::invariant_line` (`invariants.rs:128–134`, which skips `line_broken`, buses, ferries, and empty `line_path`):
- `wasm/anchor_tests.rs:321` (`t4520_a_platform_on_a_removed_piece_saves_by_its_node` — no lines).
- `wasm/built_day_tests.rs:143,147` (bus line — skipped).
- `wasm/ferry_tests.rs:367` (`d.path` is `vec![]` — skipped).
- `wasm/purpose_tests.rs:144,158` (`local` deleted; `:158` mutates a bare `Network`, not `TrackWorld`).
- `wasm/limits_tests.rs:147,149`, `wasm/ramp_speed_tests.rs:92,98`, `wasm/flyover_tests.rs:348`, `slot_tests.rs:154,157` (non-breaking metadata/limit/tph edits).

### 3.5 Watchlist for Real Invariant Bugs (Do NOT Opt Out)
- **`tests.rs::ring_fixture()` (15 call sites across 7 files):** `invariants_tests.rs:218` (`i1_quiet_on_a_circle_both_ways`) asserts `b.iter().all(|b| b.inv != "I1")` instead of `b.is_empty()`. If `ring_fixture` trips **I2** on `Drop`, that is a real circle-line `stop_gap` / `runs` bug to fix, not a fixture to opt out.
- **`bench.rs:221`:** Needs the destructuring fix (`let TrackWorld { net, .. } = w;`) for `impl Drop for TrackWorld` (already noted in `T-5490-i14-plan.md:46`).

---

## 4. Bucket C — `T-5472` Stage 1–3 Blast-Radius Heads-Up

Every test in `trainworld/sim/src/track/` that directly calls or asserts on the symbols `T-5472` deletes (`build_pending_line`, `route_runs`, `partner_back`, `exact_asymmetric` / `line_exact_asymmetric`, `route_hops*`, `route_exact_hops`, `search_hop*`, `find_hop*`, `Arrived`):

> Note: `build_pending_line`, `route_runs`, `partner_back`, and `search_hop*` are not called directly by symbol name from any test file (most are private to `wasm/crossovers.rs`, `wasm/platforms.rs`, `net/paths.rs`). All direct test-side blast radius is concentrated in **4 files / 11 tests (~854 lines)**:

| File | Test Function | Lines (~count) | Symbols Touched | T-5472 Action |
|---|---|---:|---|---|
| `wasm/exact_tests.rs` | `t4897_asymmetric_exact_runs_save_copy_and_switch` | `499–576` (~78) | `line_exact_asymmetric` ×7 | Delete in Stage 1 (covered by R18/R22) |
| `wasm/exact_tests.rs` | `t4897_asymmetric_exact_line_packs_as_two_one_way_lines_for_demand` | `577–660` (~84) | `line_exact_asymmetric` ×1 | Delete or drop asymmetric flag check in Stage 1 |
| `wasm/exact_tests.rs` | `t5197_split_and_anchor_preserve_line_back` | `1026–1150` (~125) | `line_exact_asymmetric` ×8 | Delete in Stage 1 (covered by R18/I1/I2) |
| `wasm/exact_tests.rs` | `t5244_stage2_strict_exact_aim_and_undo` | `1327–1392` (~66) | `route_exact_hops` ×2, `Arrived::None` ×2 | Delete in Stage 1 (covered by R22/R24/I2) |
| `wasm/exact_tests.rs` | `t5244_review_hop0_refuses_wrong_terminus_platform` | `1589–1638` (~50) | `route_exact_hops` ×2, `Arrived::None` ×2 | Delete in Stage 1 (covered by R22/R24/I2) |
| `wasm/exact_tests.rs` | `t5393_exact_end_side_invariant_both_ends_and_extend` | `1845–1940` (~96) | `route_exact_hops` ×1, `Arrived::None` ×1, `auto_turnbacks = false` | Delete in Stage 1 (covered by R18/R22/I1/I2) |
| `wasm/exact_tests.rs` | `t5393_exact_loop_closure_by_node_only` | `2011–2066` (~56) | `route_exact_hops` ×1, `Arrived::None` ×1 | Delete in Stage 1 (covered by R18/E4/I1) |
| `wasm/exact_tests.rs` | `t5394_exact_crossovers_per_run_invariant` | `2152–2271` (~120) | `route_exact_hops` ×2, `Arrived::None` ×2, `build_pending_line` (doc), `set_auto_crossovers(false)` ×2 | **Already in Bucket A** (delete in `T-5490`) |
| `wasm/plats_tests.rs` | `t5244_build_pending_line_enforces_stops_at_side_on_two_track` | `591–710` (~120) | Exercises `build_pending_line` | **Already in Bucket A** (delete in `T-5490`) |
| `wasm/oneleg_tests.rs` | `t3651_side_platforms_beside_passing_tracks` | `618–661` (~44; lines `647–652`) | `route_hops_plain` ×2 (`:647, :650`) | Drop legacy-save tail (`:645–659`) or route via `route_cycle` in Stage 1 |
| `wasm/vias_tests.rs` | `find_hop_repeat_segment_guard_blocks_giant_loop` | `387–401` (~15) | `find_hop`, `find_hop_relaxed`, `Arrived::None` | Delete in Stage 1 (or assert via `add_line_via_at` + R25/E5) |
