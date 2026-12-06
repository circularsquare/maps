# T-5472 (Stages 1–3) Post-T-5414 Blast-Radius & Test Audit (Read-Only Prep)

Audited on `HEAD` `79e0c606d` (post-`T-5414` `5579a239e` + `T-4442` Stage 6). Pre-T-5414 stage specs live in `notes/T-5472.md`, `notes/T-5472-s1.md`, `notes/T-5472-s2.md`, and `notes/T-5472-s3.md`. No source files were edited.

**Superseded where it differs from `notes/T-5472.md`, `-s1`, `-s2`, `-s3a` and `-s3b`** (2026-12-06). Its caller and
test lists are still useful; its stage assignments are not: `loop_back`, `Search` and `stop_spread` stay;
`partner_back`, `back_own`, `platform_misses`, `run_at_picks`, `back_run_memo`, `virtual_hops`, `partway_turn_s`,
`relaxed_insert_stops`, `route_hops_relaxed`, `extract_virtual_hops` and `VirtualHop` are S3b; R24 moves in T-5484
and R29 in S3b.

---

## 1. Gate Bugs & `docs/track-rules.md` Audit

### Critical Gate Bug in `notes/T-5472.md`
- **`notes/T-5472.md:6` still lists `runs_join` in `symbols:`**, even though `notes/T-5472-s1.md:13` removed it because `T-5414` added a live `Network::runs_join` (`net/validate.rs:423, 431`, also being tightened by `T-5526`). Running `checks/deletes.mjs notes/T-5472.md` on the union tree will fail unless `runs_join` is removed from `notes/T-5472.md:6` (still delete `TrackApi::runs_join` at `wasm/turns.rs:341` in Stage 1).
- All 88 other symbols across S1 (11), S2 (24), and S3 (53) are still present on `HEAD` — **none** were deleted by `T-5414` or `T-4442` Stage 6.

### `docs/track-rules.md` Row Check (All 49 Rows Audited)
| Row | Current `Code` Column | Status / Action |
|---|---|---|
| **R24** (`:92`) | `net/paths.rs` `find_hop_strict` | **Breaks in S3** (`find_hop_strict` deleted). Point to `net/cycle.rs` `stops` (or `invariants.rs` `stop_gap`). |
| **R29** (`:104`) | `net/paths.rs` `find_hop` | **Breaks in S3** (`find_hop` deleted). Point to `net/cycle.rs` `route_cycle` (no reversal at waypoints). |
| **R20** (`:88`) | `(target: T-5472); today net/cycle.rs route_cycle` | Drop `(target: T-5472)` and add the unified writer fn once S1–S3 land. |
| **R19** (`:87`), **E4** (`:95`) | `wasm/turns.rs` `CycleInput::of` | **Path drift from `T-5414`:** `CycleInput` moved to `net/cycle.rs:41` (re-exported by `wasm/turns.rs`); update path to `net/cycle.rs` `CycleInput::of`. |
| **R35** (`:118`), **R40** (`:129`) | `wasm/crossovers.rs` `run_line_turnbacks_core`; `net/paths.rs` `start_stand`, `arrive_stand` | **Safe / Keep:** do not rename `run_line_turnbacks_core` in S1 without updating R35; keep `start_stand`/`arrive_stand` in S3 (per S3 guardrail). |

---

## 2. Post-T-5414 Non-Test Blast Radius & Shifted Callers

### A. Stage 1 — One Line Writer Storing Both Runs (`<= -250` lines)
All 11 `## Deletes` symbols + `wasm/turns.rs::runs_join` are live. Key `T-5414` shifts and new callers:
- **`net/cycle.rs:108`** *(moved from `wasm/turns.rs` by `T-5414`)*: `CycleInput::route_edit` — delete (only caller is `wasm/oneleg_tests.rs:1130`).
- **`wasm/crossovers.rs:2240, 2273, 2382-2509, 2540, 2623`**: `sketch_cycle_runs`, `PendingLineEdit::Line.req_side`, `build_pending_line`, `settle_on_path`. **`T-5414` added `:2396-2398`** (strict-cycle `CycleInput::on_track` branch inside `build_pending_line`) — S1's unified writer must preserve strict-cycle enforcement and always emit `Op::Back { id, back: Some(...) }` when run 1 is non-empty.
- **`wasm/turns.rs:287, 331, 341, 349`**: `sketch_cycle_runs`, `runs_join`, `cycle_run_ops`. **`T-5414` added `wasm/mend.rs:98, 153`** (`mend_one`, `cycle_line`) which call `self.lay_line(...)` -> `turns.rs:331` (`sketch_cycle_runs`). Replace `:331` with the unified cycle-write helper so pre-v0.5 load mend keeps working!
- **`wasm/saves.rs:160`** *(shifted from `:147` by `T-5414`'s `mend_old_cycles`)*: `self.cycle_run_ops(l, false)` in `TrackApi::load` post-repair rejoin — replace with the unified writer.
- **`wasm/platforms.rs:414, 426, 432, 464-498, 671`**: `route_cycle_runs`, `route_simple`, `settle_on_path`, `settle_routed`, `PendingLineEdit::Line { req_side: None }`.
- **`wasm/lines.rs:40, 47-48, 96, 100, 140, 1034, 1072-1088, 1289`**: `run_line_or_offer*`, `settle_on_path`, `req_side`.
- **`wasm/detour.rs:106`**: `build_pending_line` call.

### B. Stage 2 — Delete Derived Return Run (`<= -750` lines)
All 24 `## Deletes` symbols + guardrail Rust deletes (`partner_back`, `keep_backs`, `back_path_of`) are live.
- **KEEP `line_exact_asymmetric`** (`wasm/snapshot.rs:487`, `wasm/touched.rs:101`, **`app/src/workers/clockDemand.ts:510`**): reimplement directly over stored `line_runs` + `line_back` without `Network::exact_asymmetric`.
- **`T-5414` additions/shifts to update in S2:**
  - `net/cycle.rs:127` (`CycleInput::on_track`, added by `T-5414`): calls `d.routed_back_stops(net, l)` — construct `RoutedBack { stops: ... }` from `d.runs[1]` directly.
  - `world/impact.rs:174, 176, 210, 253, 275, 285` (`T-5414` rewrite): `back_run_with`, `check_route_back`, `exact_asymmetric`, `back_to_keep`, `routed_back_stops`. Note `:253` (`Why::Kept`) and `:208-212` (`partner_brk`) vanish once every non-`runs_once` line stores `line_back`.
  - `wasm/saves.rs:83` (`reroute_against_ways`) & `world/load.rs:44, 46, 568`: `sync_back_vias`, `keep_backs`, `back_path_of`. Replace `keep_backs` + `migrate_runs.rs:155` with a `route_cycle` load pass for legacy saves missing `line_back`.
- **Other non-test callers to migrate/delete in S2:**
  - `net/derive.rs:273` & `world/history.rs:1331`: drop `back_watch(&edges)` (stored `line_back` is already tracked via `back_over`).
  - `net/paths.rs:275, 293, 316, 339, 362-372, 423, 444, 480-569`: delete `exact_asymmetric`, `back_built`, `back_laps`, `back_path_of`, `back_watch`, `any_one_way`, `way_beside`; read `self.line_back[l]` directly.
  - `net/stations.rs:813`, `net/validate.rs:279, 304-355, 407, 414, 457`, `platgoal.rs:421, 444, 467, 554`, `service/build.rs:70, 75, 340`, `vias.rs:117-124`.
  - `perdir.rs:555, 839-1197`: delete `back_way_stops`, `fwd_stops_of`, `back_own`, `back_run_of`, `back_run_with`, `partner_back`, `partner_return`, `back_partner_plats`, `routed_back`, `back_to_keep`, `keep_backs`; simplify `back_run(l)` to read stored `line_back[l]`.
  - `wasm/copy.rs:362`, `wasm/crossovers.rs:2415, 2461, 2503`, `wasm/detour.rs:74`, `wasm/legs.rs:57, 126`, `wasm/lines.rs:74-75, 182-183, 196, 318, 1122, 1133, 1294, 1334, 1358, 1379`, `wasm/links.rs:1263`, `wasm/onetrack.rs:257, 307`, `wasm/platforms.rs:494`, `wasm/route_search.rs:167`, `wasm/snapshot.rs:488`, `wasm/vias.rs:250, 254, 261, 293, 307, 336, 340`.

### C. Stage 3 — Delete Old Hop Router (`<= -1300` lines)
All 53 `## Deletes` symbols + guardrail Rust deletes (`route_hops`, `route_legs` perdir fn, `Aim`, `find_path`, `Network::route`) are live.
- **Core definitions to delete:** `net/paths.rs` (`VirtualHop`, `extract_virtual_hops`, `Arrived`, `PathTree`, `path_tree`, `route_runs`, `find_path`, `find_path_side`, `start_at_picks`, `find_hop*`, `hop_to_avoid`, `route_hops*`, `search_hop*`, `partway_turn_s`, `virtual_hops`, `route`, `hop_from_side`, `hop_want_side`, `route_exact_hops`, `closing_hop`, `carry_on_side`, `carry_worth`, `loop_back`; keep `start_stand`/`arrive_stand`/`fill_first_exact_stop`), `net.rs:1665, 1667` re-exports, `platgoal.rs:25-38, 77-107` (`HopEnds`, `Aim`), `perdir.rs:364-510` (`route_legs*`, `leg_run`, `take_legs*`), `vias.rs:43` (`hop_vias_of`; keep `HopVia`/`via_target`/`hop_vias`), `wasm/route_search.rs` (`HopMemo`/`HopKey`/`HopVal`/`SearchKey`/`StopSearches`/`OpenBase`/`route_memo`/`route_hops_memo`/`route_plain_memo`/`route_plain_close`/`turn_first`/`turn_last`/`turns_of`/`unturn_branch`/`stop_spread`; keep `turn_nodes`/`reachable_from`/`reach_from`), `wasm/platforms.rs:373` (`route_runs`), `wasm/crossovers.rs:2354` (`relaxed_insert_stops`), `world/impact.rs:160` (`fallback_route`).
- **Remaining non-test callers to migrate to `route_cycle`:**
  - `passing.rs:467` (`route_hops_t` in `lay_old_passing`)
  - `runs.rs:334` (`net.route` in `autofill_with_path`)
  - `wasm/lines.rs:121, 232, 257, 269, 304, 405, 412, 453, 790, 794, 807, 861, 1026, 1031, 1259-1357` (`route_hops`, `HopMemo`, `route_memo`, `unturn_branch`, `relaxed_insert_stops`)
  - `wasm/legs.rs:27-187` (`HopMemo`, `route_memo`, `take_legs_with`)
  - `wasm/standin.rs:47, 58, 61` (`HopMemo`)
  - `wasm/vias.rs:163, 284, 365, 372, 407` (`net.route`, `route_hops_relaxed`, `extract_virtual_hops`)
  - `wasm/platforms.rs:394-411, 1037` (`route_runs`, `route_exact_hops`, `route_hops_t`, `Arrived`)
  - `wasm/saves.rs:83` & `world/load.rs:568` (`route_hops`)
  - `bench.rs:199` (`w.net.route`)

### D. Binaries (`sim/src/bin/`) & Non-Rust Crates/Scripts
Checked all 18 binaries in `trainworld/sim/src/bin/` (`demand_mem.rs`, `realsave.rs`, `edit_bench.rs`, etc.):
- **ONLY `sim/src/bin/lanes_parity.rs` has hits** (17 other bins have 0 hits):
  - `:350` — `net.kept_back(l)` (**breaks in S2**; replace with `net.line_back[l as usize].is_some() && !net.line_broken[l as usize]`).
  - `:213` (`net.route(...)`) and `:226, :228` (`net.find_path(...)`) (**breaks in S3** — missed in `T-5472-s3.md`! Migrate or drop those two parity probes in S3).
- **`app/`**: Only `app/src/workers/clockDemand.ts:510` (`line_exact_asymmetric` — **KEPT**).
- **`pipeline/realcorridors.py:7, 141, 481`** (`route_hops`) and **`checks/deletes.test.mjs:6-30`** (`partner_back`, `keep_backs`): already excluded from `## Deletes` `symbols:` per S2/S3 guardrails.

### E. Comment-Only Hits Flagged by `checks/deletes.mjs`
`deletes.mjs` scans all `.rs/.ts/.tsx/.py/.mjs/.js/.css` outside `trainworld/notes/`, **comments included**. Scrub these or `finish --change delete` will fail:
- **S1:** `wasm/crossovers.rs:2282, 2520`, `wasm/lines.rs:1076`, `wasm/platforms.rs:437`, `wasm/turns.rs:285`, `wasm/exact_tests.rs:2148`, `wasm/oneleg_tests.rs:1116-1117`, `wasm/plats_tests.rs:591`.
- **S2:** `net/derive.rs:48`, `perdir.rs:1053, 1159`, `runs.rs:634`, `save/encode.rs:1047`, `service.rs:132`, `wasm/onetrack.rs:290`, `wasm/vias.rs:241`, `world/history.rs:1318`, `world/impact.rs:16`, `wasm/oneleg_tests.rs:1106`, `wasm/oneway_tests.rs:388, 392`, `wasm/trackflip_tests.rs:340`, `wasm/vias_tests.rs:404, 577, 590`.
- **S3:** `derived_route_tests.rs:326` (`turn_last`), `net.rs:679` (`HopEnds`), `platgoal.rs:23, 75, 400`, `vias.rs:3-4, 11, 32`, `wasm/platforms.rs:533` (`route_runs`), `wasm/vias.rs:329` (`virtual_hops`), `wasm/plats_tests.rs:502, 507-508, 529` (`hop_want_side`, `route_legs_with`, `leg_run`), `wasm/tests/route_tests.rs:415` (`carry_worth`, `PathTree`).

---

## 3. Test Fallout Manifest (1-Run Blast-Radius Grouping)

### A. Delete (Directly Testing Deleted Internals — Covered by `docs/track-rules.md`)
| Stage | File | Test Function (lines) | Deleted Symbols | Covered By |
|---|---|---|---|---|
| **S1** *(or T-5490)* | `wasm/plats_tests.rs` | `t5244_build_pending_line_enforces_stops_at_side_on_two_track` (`:591-710`) | `build_pending_line` | R22, R24, I2 *(T-5490 Bucket A)* |
| **S1** *(or T-5490)* | `wasm/exact_tests.rs` | `t5394_exact_crossovers_per_run_invariant` (`:2148-2271`) | `build_pending_line`, `route_exact_hops`, `Arrived` | R18, R22, R24, D1, I1, I2 *(T-5490 Bucket A)* |
| **S1** | `wasm/oneleg_tests.rs` | `t5420_cycle_routed_return_kept_on_one_way_legs` (`:1116-1144`) | `route_edit`, `back_way_stops` | R18, R20, I1 |
| **S2/S3** | `wasm/oneleg_tests.rs` | `t4045_stop_tiers_memo_matches_uncached_on_oneway_bypass` (`:1061-1082`) | `HopMemo`, `back_run_memo`, `back_run_of`, `take_legs_with` | R20, R21 |
| **S3** | `wasm/exact_tests.rs` | `t5244_stage2_strict_exact_aim_and_undo` (`:1324-1392`), `t5244_review_hop0_refuses_wrong_terminus_platform` (`:1585-1638`), `t5393_exact_end_side_invariant_both_ends_and_extend` (`:1845-1940`), `t5393_exact_loop_closure_by_node_only` (`:2011-2066`) | `route_exact_hops`, `Arrived` | R18, R22, R24, E4, I1, I2 *(or swap the 1–2 `route_exact_hops` asserts in `t5393_*` to `route_cycle` if keeping the API-level parts)* |
| **S3** | `wasm/tests/route_tests.rs` | `stop_tiers` `HopMemo`/`PathTree` budget parity test (`:390-422`) | `HopMemo`, `PathTree`, `carry_worth` | R20, R21 |
| **S3** | `wasm/vias_tests.rs` | `find_hop_repeat_segment_guard_blocks_giant_loop` (`:387-401`) | `find_hop`, `find_hop_relaxed`, `Arrived`, `HopEnds` | R25, R29, E5 *(or rewrite via `add_line_via_at`)* |

> **Keep intact:** `wasm/exact_tests.rs:499-660, 1026-1150` (`t4897_*`, `t5197_*`) assert `line_exact_asymmetric`, which is **KEPT** by Stage 2 (used by `clockDemand.ts:510`).

### B. Migrate (Real Player Behavior Tested via Old Helpers)
- **Stage 1 (`runs_join`, `cycle_run_ops`):**
  - `wasm/turns_tests.rs:114, 333` (`b.runs_join(0)` / `a.runs_join(0)`): switch to `net.check_line(0).is_ok()` (or `net.runs_join(net.line_path(0), &back)`).
  - `wasm/oneleg_tests.rs:1088-1114` (`t5420_load_repair_leaves_unrelated_unjoined_line`): drop `:1095` (`cycle_run_ops`) and `:1107` (`keep_backs`), keep the R32 load-isolation assertion.
- **Stage 2 (`kept_back`, `back_watch`, `any_one_way`, `way_beside`, `back_to_keep`, `back_run_with`, `back_run_of`):**
  - `legacy_merge_tests.rs:122, 127, 263, 269`: replace `kept_back(l).is_some()` with `line_back[l].is_some() && !line_broken[l]`.
  - `wasm/lanes_tests.rs:373-411`: replace `back_run_of`/`kept_back`/`back_watch` with `line_back`/`check_line`/`back_over`.
  - `wasm/exact_tests.rs:1663, 2136, 2141`: replace `back_to_keep` / `kept_back` with `line_back[l]`.
  - `wasm/plats_tests.rs:582`: read stored `a.w.net.back_path(l)` instead of `back_run_with`.
  - `wasm/trackflip_tests.rs:346, 348`, `wasm/oneway_tests.rs:395`, `wasm/purpose_tests.rs:99`, `tests.rs:388`: delete the single internal `any_one_way()`/`way_beside()`/`back_watch()` assertion lines; keep the rest of each behavioral test.
- **Stage 3 (`Network::route`, `find_path`, `route_hops_plain`, `route_plain_close`, `HopMemo`):**
  - `derived_tests.rs:266`, `gap_pass_tests.rs:210`, `tests.rs:1426, 1736, 1738, 2437`, `wasm/lanes_tests.rs:145, 242, 245`, `wasm/plats_tests.rs:558`: replace `net.route(...)` with `route_cycle` (or `add_line` / `set_line_with_trains`).
  - `wasm/oneway_tests.rs:58-59, 65-66`, `wasm/trackrec_tests.rs:67, 70-71, 147`: replace `net.find_path(...)` with `CycleInput` + `route_cycle` (or `reach_from`).
  - `wasm/oneleg_tests.rs:408, 647, 650`, `wasm/plats_tests.rs:696`, `wasm/stop_pass_tests.rs:81`, `wasm/turn_tests.rs:224, 228`: drop `&mut HopMemo::new()` args (and drop `:696` cache-parity line; migrate `:647, 650` and `:224` to `route_cycle`).

### C. Impact on Open Routing Bugs (`T-5498`, `T-5499`)
- **`T-5498` (P5 `best_slot_among` branch-stop insert order):** **Eliminated / absorbed by Stage 3.** `best_slot_among` (`wasm/route_search.rs:675`) is built entirely on `OpenBase`, `HopMemo`, `route_memo`, and `stop_spread` — all deleted in Stage 3. Do **not** land `T-5498` before `T-5472` (its fix would be deleted); instead, make Stage 3's `route_cycle`-based stop insertion score full cycle cost directly.
- **`T-5499` (4-track pair crossing + `OneWayReach`):**
  - 4-track pairing (`net/conns.rs`, `compile.rs`): **untouched** by `T-5472`.
  - `OneWayReach` (`wasm/lines.rs:1122, 1133`): **directly touched by Stage 2**, which deletes `net.any_one_way()`. Drop the `!net.any_one_way()` early-out in `one_way_blocks*` (since `one_way_component` already tracks `has_one_way`); the false-positive BFS bug itself remains for `T-5499`.

---

## 4. What Could Go Wrong & Undo Cost

1. **NYC `edit_bench` / `stop_tiers` latency regression in Stage 3 (Medium risk, Medium undo cost):**
   - *Failure mode:* Removing `HopMemo` + `PathTree` + `OpenBase` and calling full `route_cycle` per candidate station in `stop_tiers` / `best_insert` could blow up hover/click time on 49-stop NYC lines.
   - *Keep `<= 2` runs:* Keep Stage 3's replacement `route_cycle` scan keyed by one shared per-stop Dijkstra/search cache (or pre-filter unreachable stations via `reach_from` before calling `route_cycle`), and benchmark `edit_bench` once right after S3 compiles — before touching tests.
2. **Legacy save load (`T-007-real-nyc.save`, `tallinn-repro-day77.save`) or `wasm/mend.rs` breakage in Stages 1–2 (High risk, Low undo cost):**
   - *Failure mode:* Deleting `sketch_cycle_runs`/`keep_backs`/`back_to_keep` without updating `wasm/turns.rs:331` (called by `mend.rs:98`), `wasm/saves.rs:160`, and `world/load.rs:46` leaves pre-v0.5 lines with `line_back == None` and trips I1/broken-line checks on load.
   - *Keep `<= 2` runs:* Migrate `turns.rs:331` + `saves.rs:160` in S1 and `world/load.rs` + `save/migrate_runs.rs` in S2 in the **same first edit pass**, then verify with `cargo test --lib` + `realsave` once per stage.
3. **Gate failure on `runs_join` or stray comments in `checks/deletes.mjs` (Certain if unfixed, Trivial undo cost):**
   - *Failure mode:* `notes/T-5472.md:6` still lists `runs_join` (now live in `net/validate.rs:431`), and ~30 comment-only hits remain across `.rs` files.
   - *Keep `<= 2` runs:* Remove `runs_join` from `notes/T-5472.md:6` before starting, scrub the §2E comment list during each stage's edit pass, and run `node trainworld/checks/deletes.mjs trainworld/notes/T-5472-sN.md` right after `agent_cargo.py test` so there is no extra cleanup round.
