# T-5484 (Stage 4) Blast-Radius & Test Audit (Read-Only Prep)

Audited on `HEAD` `2d4d74a89` (before `T-5472` lands; `T-5484-design.md` was drafted on `9834fe3c8`).
Unblocked by `T-5522` Option 2/B (`RunStop` already names station node + side + `place`, not piece; `notes/T-5522-design.md:19-20, 134-137`).
Assumes **Option A** (preserve pre-level-72 `LOS1`/`LPF1`/`LPF2`/picks on load).

**Superseded where it differs from `notes/T-5484.md`** (2026-12-06): that note holds the gates (C1 `<= -250`, union
`<= -700`), the steps and what moved to S3b. Use this file for caller lines, the §2D comment list and the §3B test
list. In particular:
- `line_ones`, `line_plats`, `runs_plats`, `refresh_line_views`, `picks_at`, `with_ones`, `turned_ones_insert`,
  `path_serves_at` and `StopRules.ones`/`.plats` are **not** deleted here (§2A, §2B say they are).
- §2C is wrong where it counts the hop router's readers as gone with T-5472: those left for S3b survive this stage.
- §4: stand-ins are resolved by `notes/T-5484.md` C2 step 2 (run 1 by index from `line_back.stops`), and `keep_plats`
  is replaced by the fixed-point re-split plus `settle_auto`, not a bare `settle_auto` pass.

---

## 1. Governing `docs/track-rules.md` Rows

| Row | Summary | T-5484 Relevance |
|---|---|---|
| **R12** (`:70`) | One-way is a setting on a single track; changing it never re-lays track. | Governs `T-5529` one-way → two-way toggle (`wasm/tracksel_tests.rs:83-104`). |
| **R17** (`:80`) | A platform serves one direction only when every track it touches runs one way. | Determines one-way-by-track vs player one-way stop (`ones_of`, `T-5529`). |
| **R18** (`:86`) | A line is a closed stop list: run 0 out and run 1 back, each stop naming station, single track and side. `(target: T-5484)` | Core invariant of Stage 4: `runs` is the sole stop record; delete `ones`/`picks`/`plats` views. |
| **R19** (`:87`) | Out-and-back is an editor shortcut that writes run 1 as run 0 reversed. | Simple-mode `autofill` becomes a thin mirror/split helper without `way_stops`/`smart_picks`. |
| **R20** (`:88`) | Cycle written by one writer, routed by one router, stored once. `(target: T-5472)` | Landed right before T-5484; eliminates ~40% of current view callers before Stage 4 starts. |
| **R21** (`:89`) | Router takes cheapest full cycle in effective seconds. | `net/cycle.rs:590` (`stops()`) absorbs Auto platform/complex-leg selection. |
| **R22** (`:90`) | A pinned stop keeps station, track and side clicked and is never redirected. | Exact stops + player-set one-way stops (`Pin::Pinned`, `place: None`) + picked stand-ins. |
| **R23** (`:91`) | An Auto stop may move to another platform of its station when track changes. `(target: T-5484)` | Point `Code` to `net/cycle.rs` `stops()` after widening Auto acceptance. |
| **R24** (`:92`) | Train stops only at a platform serving the track and direction it arrives on. | Point `Code` to `net/cycle.rs` `Pass::stops` in this stage (`find_hop_strict` itself survives until S3b). |
| **R29** (`:104`) | A train never turns back at a waypoint. | Unchanged here: `find_hop` survives until S3b, which moves the row. |
| **R32–R33** (`:115-116`) | Edit applies first; untouched lines keep cycle; touched lines reroute or mark broken. | Governs `world/impact.rs` and `T-5529` (`tracksel_tests.rs:94-97`). |
| **R35** (`:118`) | Removing a stop, platform or station always succeeds, even if line stops running. | Governs `removal_runs` (`wasm/lines.rs:1376`) and `wasm/onetrack.rs:254-269`. |
| **E4** (`:95`) | A loop set to run one way has run 0 only. | Preserved in `ones_of` (`runs.rs:531`) and `sync_stops` (station-list-only sync). |

---

## 2. Non-Test Blast Radius (`trainworld/sim/src/track/` + `bin/realsave.rs`)

All line numbers are on `HEAD` `2d4d74a89`. Every caller is tagged with whether it **Survives T-5472** (T-5484 must handle) or is **Deleted by T-5472** (no T-5484 work needed).

### A. Core Definitions & Views to Delete (Survive T-5472 → Delete in T-5484)

| File | Lines (`HEAD`) | Symbols / Fields | Action |
|---|---|---|---|
| `net.rs` | `:551-566`, `:592` | `LineData.{ones, picks, plats}` + doc comments | Delete fields & update `runs` doc comment (scrub `sync_views`/`smart_picks`/`pick_ops`/`tidy_plats` comments). |
| `net.rs` | `:633-637`, `:657-659` | `plats_moved` (`self.plats`), `ones_flipped` (`self.ones`) | Remove `.plats`/`.ones` loops; keep `.runs` loops. |
| `net.rs` | `:672-706`, `:711-724` | `StopRules.{ones, plats}`, `with_ones`, `tidy_plats` | Delete fields/fns (`StopRules` keeps `vias`, `line`, `run`). |
| `net.rs` | `:1233-1239` | `Network.{line_ones, line_picks, line_plats, picks_due}` | Delete columns. |
| `net/store.rs` | `:116-119`, `:510-512`, `:626-628`, `:965-987` | Initialisers, `alloc_line` pushes, `line_data` clones, `line_ones`/`line_picks`/`line_plats` getters | Delete all; `line_rules` drops `ones`/`plats`. |
| `net/derive.rs` | `:279` | `self.refresh_line_views()` | Delete call. |
| `net/edit.rs` | `:356-370`, `:392`, `:417-424`, `:464-466` | `set_line` `d.sync_views`, `o.ones != d.ones`, `line_ones`/`line_picks`/`line_plats` writes & clears | Replace `d.sync_views(self)` with station-list-only `d.sync_stops(self)`; delete view writes/clears. |
| `perdir.rs` | `:43-60`, `:549-639`, `:689-698`, `:776-836`, `:1137-1147` | `pick_of`, `tidy_picks`, `way_stops`, `sister_of`, `sister_pick`, `has_sister_pick`, `way_runs`, `picks_with`, `old_picks`, `smart_picks`, `picks_gone`, `pick_for`, `keep_old_picks` | Delete all. |
| `platgoal.rs` | `:43-73`, `:386-408`, `:445-583` | `picks_at`, `StopsAt`, `moved_at`, `stops_at`, `path_serves_at`, `plats_now`, `line_places`, `keep_plats` | Delete all (`platgoal.rs:286, 308` switch from `line_plats` to `line_runs`). |
| `runs.rs` | `:267-420`, `:545-553`, `:586-627`, `:629-631`, `:649-675` | `autofill_with_path`, `split_stale`, `sync_views`, `asymmetric`, `runs_plats`, `refresh_line_views` | Delete; merge simple path-hinted one-way-by-track split into `autofill`; reduce `sync_views` to station-list-only `sync_stops` (no `ones`/`picks`/`plats`); keep `ones_of` (`:529-540`). |

### B. Non-Test Callers to Update (Survive T-5472 → Migrate to `line_runs` in T-5484)

> **Delta vs `T-5484-design.md`:** Items marked **`[NEW]`** were missed or shifted on `HEAD` `2d4d74a89`.

| File | Lines (`HEAD`) | Current Usage | Post-T-5484 Replacement |
|---|---|---|---|
| `net/cycle.rs` | `:590-620` **`[shifted from :479]`** | `stops()` accepts `arr == node \|\| arr == serves` | Widen Auto branch to accept any serving stop node of `node`'s station/complex (`R23`). |
| `net/cycle.rs` | `:126` | `CycleInput::on_track`: `d.sync_views(net)` | Drop (`set_line` derives `stops`; `routed_back_stops` already gone in T-5472 S2). |
| `perdir.rs` | `:646-685`, `:708-771` | `stop_ways`, `stand_in` call `way_stops`, `line_picks`, `rules.ones` | Rewrite directly over `self.line_runs(l)` (and drop 300 m walk branch at `:122-141` if Anita approves Q1). |
| `platgoal.rs` | `:286`, `:308` **`[NEW]`** | Platform occupancy counts read `self.line_plats(l)` | Count from `self.line_runs(l)` (`rs.node == n && rs.side == side && rs.place == Some(place)`). |
| `passing.rs` | `:408`, `:463` | `net.line_places(l)`, `d.sync_views(net)` | Read `(rs.node, rs.side, rs.place)` from `net.line_runs(l)`; drop `d.sync_views(net)` (`:467` `route_hops_t` gone in T-5472 S3). |
| `service/build.rs` | `:342-344` | `net.way_stops(...)` for `min_plat` | Collect stop nodes from `net.line_runs(l)` (`:70, :75` `back_run_with`/`fwd_stops_of` gone in T-5472 S2). |
| `legacy.rs` | `:289` **`[NEW]`** | `line_pins` reads `net.line_ones(l)` | Use `crate::track::runs::ones_of(net, net.line_runs(l), net.line_one_way[l as usize])`. |
| `wasm/lines.rs` | `:32, 62, 94, 134, 531-534, 583, 1050, 1054, 1300-1320, 1330-1352, 1388` | `autofill_with_path`, `sync_views`, `turned_ones_insert`, `served_both_ways`, `line_ones`, `with_ones` | Delete `turned_ones_insert` & `served_both_ways`; call rewritten `autofill` (with `Option<&[PathEntry]>`); `one_way_stop` (`:524-567`) mutates `d.runs` directly; `line_one_stops` (`:605`) calls `ones_of`. |
| `wasm/platforms.rs` | `:231`, `:388, 428-430, 491, 542, 608, 624`, `:1163, 1167` **`[NEW :1163,1167]`** | `net.line_places(other)`, `sync_views`, `autofill_with_path`, `d.plats.iter()/contains` | Read `net.line_runs(other)` at `:231`; drop `sync_views`; call `autofill` at `:430`; at `:1163,1167` check `d.runs.iter().flatten().any(\|r\| r.node == s && r.side == side && r.place == Some(p))`. |
| `wasm/stopchip.rs` | `:36-39` | `picks_with`, `d.picks` | Validate `at` serves `heading` in `stop`'s group and check `d.runs[run_idx]` directly instead of `picks_with`/`d.picks`. |
| `wasm/crossovers.rs` | `:2390-2392, 2410, 2454, 2501` **`[NEW :2454]`** | `d.sync_views`, `autofill_with_path`, `d.plats.retain(...)` | Drop `sync_views`; use `autofill`; at `:2454` clear `rs.place = None` on Auto stops at `relocated.hop.1` in `d.runs`. |
| `wasm/onetrack.rs` | `:216, 259-260` | `line_picks`, `autofill_with_path`, `d.sync_views` | Drop `:216` (already covered by `:217` `line_runs` check); use `autofill` and drop `d.sync_views` (`:257, 307` `check_route_back` migrated in T-5472 S2). |
| `wasm/copy.rs` | `:342-344` | Remaps `d.ones`, `d.picks`, `d.plats` | Delete 3 lines (`d.runs` is already remapped right below). |
| `wasm/links.rs` | `:1225`, `:1268` **`[NEW]`** | `line_picks` check; `d.plats.iter().any(\|p\| !d.stops.contains(&p.0))` | Drop `:1225` (check `line_runs`); `:1268` check `d.runs[1].iter().any(\|r\| !d.stops.contains(&r.node))` (or remove if `set_line` no longer tidies `plats`). |
| `wasm/stations.rs` | `:973` **`[NEW]`** | `d.plats.iter().any(\|p\| !d.stops.contains(&p.0))` | Same as `wasm/links.rs:1268` — delete this `LPF2`/exact `plats`-tidying workaround once `line_plats` is gone! |
| `world/ops.rs` | `:72, 89`, `:666-668`, `:901` | `line_plats`/`line_ones` guards; `o.plats`/`d.plats` T-5197 workarounds | Simplify `:72, 89` to `line_runs`-only predicates; delete `:666-668` and `:901` (they only existed because `set_line` tidied `line_plats` against `stops`!). |
| `world/reroute.rs` | `:257` **`[NEW]`** | `d.plats.iter().any(\|p\| !d.stops.contains(&p.0))` | Same T-5197 workaround — delete once `line_plats` is gone. |
| `world/impact.rs` | `:45, 127-128, 211, 250-258, 279-284, 311-324` | `Frozen.picks`, `split_stale`, `autofill_with_path`, `sync_views`, `StopMoved` diff | Snapshot `(serves, node, side, place)` from `line_runs` in `Frozen`; remove `split_stale` & `sync_views`; diff `StopMoved` directly from `runs` (both platform move and stand-in move). |
| `world/load.rs` | `:42, 48, 60, 542` | `keep_old_picks()`, `keep_plats()` | Delete `keep_old_picks()` (folded into Option A `migrate_runs` or dropped); replace `keep_plats()` at `:60, 542` with a direct `settle_auto` pass over live rail lines. |
| `save/encode.rs` | `:109-120`, `:457-473`, `:1122-1154` | `picks_due`/`d.picks`, `LOS1` writer, `LPF2` writer | Write `1` per stop at `:110-120`; delete `LOS1` and `LPF2` writers. |
| `save/decode.rs` | `:98-137`, `:467-483`, `:787-801`, `:1104-1136` | Populates `net.line_{ones,picks,plats}` and `picks_due` | Write into a load-only `Network::load_stop_views` table (do NOT prefix `legacy_`/`old_`/`compat_`). |
| `save/migrate_runs.rs` | `:22-25, 55, 73, 96, 110, 124, 135, 154, 183` | Reads `line_rules`/`line_picks`, calls `way_stops`, `refresh_line_views` | Read from `load_stop_views`, resolve stand-ins from stored `path` without `way_stops`, sync `stops`, then clear `load_stop_views`. |
| `bin/realsave.rs` | `:520-521, 825` | Sets `net.picks_due` | Delete (no longer needed once `picks_due` is removed). |

### C. Callers Already Deleted by `T-5472` (Do NOT Double-Count)

These show up on `HEAD` `2d4d74a89` but vanish when `T-5472` Stages 1–3 land:
- `net/cycle.rs:107-116` (`route_edit`, S1)
- `net/paths.rs:290, 352, 372, 423, 444, 480, 570, 1057-1074` (`partner_return`, `back_run_with`, `back_laps`, `hop_from_side`, `hop_want_side`, S2/S3)
- `net/validate.rs:279, 334` (`check_route_back`, S2)
- `perdir.rs:383, 430-435, 840, 861, 882-941, 1110-1197` (`fwd_stops_of`, `back_own`, `back_way_stops`, `partner_back`, `back_run_with`, `route_legs`, S2/S3)
- `platgoal.rs:38` (`HopEnds`, S3)
- `runs.rs:636-642` (`routed_back_stops`, S2)
- `service/build.rs:70, 75` (`back_run_with`, `fwd_stops_of`, S2)
- `vias.rs:124` (`back_own`, S2)
- `wasm/detour.rs:74`, `wasm/vias.rs:249-340`, `wasm/lines.rs:1283, 1290-1295, 1326-1342` (`settle_on_path`, `back_run_with`, `back_run_memo`, `route_memo`, `HopMemo`, S1/S2/S3)
- `wasm/route_search.rs:241, 300, 328, 364, 428, 556, 700, 776` (`route_memo`, `with_ones`, S3)
- `wasm/crossovers.rs:2461` (`back_run_with`, S2)
- `world/impact.rs:174-176` (`back_run_with`, `check_route_back`, S2)

### D. Comment-Only Hits That `checks/deletes.mjs` Still Counts

Scrub these comments or `finish --change delete` will fail:
`net.rs:558, 565, 592`, `net/paths.rs:567`, `net/stations.rs:818`, `platgoal.rs:6, 53, 385`, `runs.rs:2, 265, 312`, `runs_tests.rs:1`, `save/frame.rs:10`, `save/tests.rs:966, 1262`, `vias.rs:264`, `wasm/exact_tests.rs:756, 1148, 1376, 1574`, `wasm/onetrack.rs:252`, `wasm/platforms.rs:419, 838`, `world/load.rs:48`, `world/ops.rs:666`.

---

## 3. Test Fallout Manifest

15 test files have hits or behavioral coupling. Grouped into **Delete** vs **Migrate** with exact function names and `docs/track-rules.md` citations.

### A. Delete (Solely Testing Deleted Internal View Sync / `picks_due` / Stale-View Storage)

| File | Test Function (`HEAD` lines) | Why Delete | Covered By (`docs/track-rules.md`) |
|---|---|---|---|
| `runs_tests.rs` | `t5416_views_derive_from_runs_and_edge_cases` (`:188-215`) | Asserts `sync_views` writes `d.ones`/`d.picks`/`d.plats` matching `expected`. (Keep a 5-line check of `ones_of` & `d.stops` if desired, or delete whole test.) | **R18**, **E4**, I2 |
| `save/tests.rs` | `stored_picks_read_back_and_a_later_code_is_unread` (`:222-250`) | Asserts `net.line_picks` round-trips and `picks_due` is empty. Replaced by new Option A pre-72 migration round-trip test. | **R18** |
| `wasm/exact_tests.rs` | `t5202_exact_stop_check_scoped_to_affected_lines` (`:1151-1245`, specifically `:1191-1192` stale `line_plats`/`line_picks` injection) | Injecting corrupt `line_plats`/`line_picks` is impossible once those columns do not exist; either **delete** the stale-view sub-case or **migrate** `:1223,1234` to `line_runs`. | **R18**, **R22**, **R32** |
| `wasm/stand_in_tests.rs` | Tail sub-case of `t4938_tap_on_sister_node_overrides_own_node_that_serves_too` (`:210-217`) | Directly mutates `d.picks = vec![(both, other)]` to test old `way_stops` ignoring non-sister picks. Delete those 8 lines; keep `:164-209` (migrated). | **R18**, **R23** |

> All other tests in the 15 files test real player behavior and must be **migrated**, not deleted.

### B. Migrate (Behavioral Tests — Switch Assertions from Views to `line_runs` / `line_visits` / `line_stop_picks`)

#### 1. Adding / Reordering / Deleting Stops & Stand-Ins (`R18`, `R19`, `R23`, `R35`)
- **`wasm/perdir_tests.rs`** *(Primary Stage 4 acceptance suite — keep all 4)*:
  - `t3348_split_legs_stop_each_way_on_its_own_leg` (`:97-168`): replace `net.line_picks(l)` (`:115, 139, 142, 145, 152, 155, 157, 161, 164`) with helper checking `runs` has `RunStop { serves: click, node: other, .. }` (and drop `back_run` if not already migrated by T-5472).
  - `t4678_shift_click_on_each_split_leg_is_a_one_way_stop` (`:174-203`): replace `line_picks` (`:188`) and `line_ones` (`:189`) with `runs` / `ones_of` assertions.
  - `t3348_one_track_pair_on_double_stops_both_ways` (`:209-253`): replace `line_picks` (`:227, 234, 239, 244`) with `runs` stand-in helper.
  - `t4715_staggered_tram_stops_y_branch_and_straight` (`:259-353`): replace `line_picks` (`:306, 310, 319, 321, 345`) with `runs` stand-in helper. *(Note: if Anita drops 300 m non-complex stand-ins in Q1, verify whether `nw`/`se`/`in_alt` at ~106 m are in the same complex or need same-station setup.)*
- **`wasm/stand_in_tests.rs`**:
  - `t4909_tap_on_the_other_nodes_moves_the_forward_run` (`:72-101`): replace `line_picks` (`:80, 92`) with `runs`.
  - `t4909_tap_on_the_return_node_sets_its_pick` (`:106-132`): remove `d.picks.clear()` (`:111`, already mutates `d.runs` at `:112-118`); replace `line_picks` (`:109, 130`) with `runs`.
  - `t4938_tap_on_sister_node_overrides_own_node_that_serves_too` (`:164-209`): replace `line_picks` (`:183, 191, 204, 207, 209`) with `runs`.
- **`wasm/oneleg_tests.rs`**:
  - `t3605_side_by_side_stations_are_stops_of_their_own` (`:237-275`), `t4748_leg_end_served_once_by_the_arriving_run` (`:510-547`), `t4772_way_change_lists_a_line_moved_to_another_platform` (`:548-569`), `t3711_one_way_stop_at_a_two_way_platform` (`:928-992`), `t4749_platform_buttons_turn_one_platform_each` (`:1013-1064`): replace `line_picks`/`line_ones` assertions (`:249, 252, 522, 553, 947, 951, 955, 1028, 1035`) with `runs` / `ones_of`. (`t5420_cycle_routed_return_kept_on_one_way_legs` `:1131` is already migrated by T-5472 S2.)
- **`derived_route_tests.rs`**:
  - `t4036_picks_at_anchors_as_split` (`:426-450`) & `t3961_split_legs_as_anchors_as_split` (`:517-566`): replace `line_picks` (`:436, 535, 544, 547, 553`) with `runs` stand-in helper.
- **`wasm/vias_tests.rs`**:
  - `lrw2_round_trips_return_via_beside_picked_station` (`:407-465`): replace `line_picks` (`:437`) with `runs`.

#### 2. Pinned Platforms & Auto Platform Re-Pick (`R22`, `R23`)
- **`runs_tests.rs`**:
  - `t5416_stops_at_pick_after_add` (`:97-112`): replace `line_places(l)` (`:110`) with `line_runs(l)`.
  - `t5416_migrated_one_way_stop_is_pinned_without_place` (`:328-343`): keep under Option A; replace `line_ones(l)` (`:335`) with `ones_of`, and populate `load_stop_views` (or encode pre-72 bytes) before calling `migrate_runs()`.
- **`wasm/plats_tests.rs`**:
  - `t4771_picks_save_by_slot_and_load_on_the_same_tracks` (`:117-141`) & `t4771_a_pick_on_no_track_or_platform_is_unread` (`:176-202`): write/read `line_runs` (or test `LRS1` + legacy `LPF2` decode).
  - `t4772_two_lines_end_on_two_platforms_of_a_four_track_terminal` (`:223-260`) & `pick_at` helper (`:328-330`, used by `t4773_*`, `t5195_*`, `t5199_*`): read `line_runs(l)`.
  - `t5244_interior_return_side_ones_never_forces_outbound_run` (`:505-593`): replace `line_ones` (`:568`) with `ones_of` (`:582` `back_run_with` gone in T-5472 S2).
- **`wasm/exact_tests.rs`**:
  - `t5122_exact_manual_rules_and_simple_termini` (`:278-345`), `t4897_track_edits_refuse_to_move_exact_stored_stop_points` (`:661-820`), `t5249_remove_platform_with_stopping_lines` (`:821-1025`), `t5409_exact_midline_track_delete_reports_oneway_not_platform` (`:2272-2348`): replace `line_picks`/`line_plats`/`line_ones` reads (`:337, 339, 699, 735, 743-748, 759, 772, 779, 781, 843, 2327`) with `line_runs` / `ones_of`.
- **`wasm/trackflip_tests.rs`**:
  - `t4772_lines_keep_their_platforms_at_an_aa_station` (`:584-606`): replace `line_plats` (`:594, 597, 600, 604, 605`) with `line_runs` `(node, side, place)` helper.
- **`wasm/connect_tests.rs`**:
  - `t4772_a_feeder_deleted_moves_a_line_to_the_platform_it_reaches` (`:302-326`): replace `pick` closure (`:315`) to read `line_runs`.
- **`overtake/tests.rs`**:
  - `construct_preserves_lone_stopping_line_and_existing_picks` (`:473-494`): replace `line_places(local)` (`:481, 488, 490, 492`) with `line_runs(local)`.
- **`wasm/lanes_tests.rs`**:
  - `t5418_lane_joins_compose` (`:1095-1151`): set/assert `runs` places instead of `line_plats` (`:1136, 1143, 1145, 1150`).

#### 3. Shift-Click One-Way Stops (`R18`, `R22`)
- **`wasm/stop_pass_tests.rs`**:
  - `t4819_a_one_way_stop_keeps_its_way_when_its_piece_joins_the_other_way` (`:343-376`): replace `line_ones(id)` (`:358, 372, 375`) with `ones_of(&a.w.net, a.w.net.line_runs(id), false)`.

#### 4. `T-5529` Left-Hand One-Way → Two-Way Toggle (`R12`, `R17`, `R23`, `R32`, `R33`)
- **`wasm/tracksel_tests.rs`**:
  - `t3662_one_kerbside_piece_switched` (`:83-104`): no deleted symbol hits, **but directly affected by deleting `split_stale` + `autofill_with_path`**. Today `:95-96` only asserts `line_broken == check_line().is_err()` because left-hand `lines[1]` (`[p, n, s, q]`) broke under the old `split_stale` → `autofill_with_path` path. Verify both `right_hand = true` and `false` keep all 4 lines unbroken after T-5484 (unblocking `T-5529` to tighten `:95-96` to `!net.line_broken[l]`).

#### 5. Save-Load Tests (`save/tests.rs`)
- `t4910_standin_platform_pick_survives_save_load_and_round_trips` (`:970-1058`): assert `line_runs` instead of `line_picks`/`line_plats` (`:1017-1053`).
- `t4910_legacy_lpf1_decodes_and_upgrades_to_lpf2` (`:1059-1105`): run `migrate_runs()` after `decode_read` and assert `LRS1` carries the migrated platform picks (no longer writes `LPF2`).
- `t4910_lpf2_malformed_entries_counted_unread_and_truncated_refused` (`:1111-1190`): assert `unread` counts and `load_stop_views` / `migrate_runs` result instead of `line_plats`.
- `t5005_ltw1_with_lpf2_twin_picks_loads_with_zero_unread` (`:1192-1260`): assert `line_runs` after load.
- `t5395_convert_frame_preserves_all_non_geometric_blocks` (`:1265-1438`): remove `d0.picks = vec![]` (`:1342`) and `picks_due` (`:1346, 1407`).
- `t5395_keyed_piece_skips_dead_piece_preserves_faces_and_picks` (`:1439-1502`): set/assert `line_runs` instead of `line_plats` (`:1470, 1494`).
- **Add 1 new test:** Pre-level-72 save containing `LOS1` + per-stop picks + `LPF2` (no `LRS1`) loads through `TrackWorld::reload_with`, preserves pinned one-way stops / stand-ins / platform picks in `line_runs`, re-encodes as `LRS1` only (no `LOS1`/`LPF2`), and a second save is byte-identical.

---

## 4. Save-Load Boundary Check (Option A)

Verified across `save/decode.rs`, `save/encode.rs`, `save/migrate_runs.rs`, and `world/load.rs`:

1. **No save-level bump needed.** `encode.rs` keeps the TWT7 body layout intact by writing `1` ("stored, 0 picks") per stop at `:110-120`, and simply omits the optional `LOS1` (`:457-473`) and `LPF2` (`:1122-1154`) trailing blocks. `LRS1` (level 72) already encodes `(node, side, pin, place, serves)` for every stop of both runs.
2. **Pre-level-72 `LOS1` / `LPF1` / `LPF2` / per-stop picks load path (Option A):**
   - `decode.rs` populates a transient `Network::load_stop_views` table (do **not** name `legacy_*`/`old_*`/`compat_*` — `checks/deletes.mjs:17` flags those) from per-stop picks (`:98-114`), `LOS1` (`:467-483`), `LPF1` (`:787-801`), and `LPF2` (`:1104-1136`).
   - `decode.rs:136` still leaves `net.line_runs[id] = [vec![], vec![]]` until `LXS2` (`:1137`) or `LRS1` (`:1220`) decodes it, or `migrate_runs()` derives it.
   - `world/load.rs::reload_with` runs in order:
     1. `net.derive(&t)` (`:35`)
     2. `T-5472` S2's legacy missing-`line_back` backfill (`route_cycle`)
     3. `net.migrate_runs()` (`:49`):
        - Skips lines that already decoded `LRS1`/`LXS2`.
        - For pre-72 lines, reads `ones`/`picks`/`plats` from `load_stop_views`.
        - **No `way_stops` / no `back_run`:** resolves stand-ins directly by matching `(s, m)` in `picks` against nodes actually visited by stored `line_path` (run 0) and `line_back` (run 1).
        - `derive_legacy_runs` (`migrate_runs.rs:95-105`) converts every simple-line `LOS1` entry `(st, sd)` (where `sd < 2`, `has[0] != has[1]`, and `can_one_stop(st)`) to `RunStop { side: sd, place: None, pin: Pin::Pinned, .. }` — exact parity with `t5416_migrated_one_way_stop_is_pinned_without_place`.
        - Calls `sync_stops` (station list) and **clears `load_stop_views`** so zero stale state survives load.
     4. `merge_old_stations()` (`:51`), `lay_old_loops()` (`:55`), `lay_old_passing()` (`:57`)
     5. Replace `net.keep_plats()` (`:60`, `:542`) with a direct `settle_auto` pass over live rail lines' `[line_path, line_back]`.
3. **Byte-identical round-trip & real-save gate:** Load → save → load → save on `T-007-real-nyc.save` and `tallinn-repro-day77.save` must produce byte-identical second saves, unchanged `check_line` per line, and NYC total rail trips within 1%, plus `node trainworld/checks/t1826-saves.mjs`.

---

## 5. What Could Go Wrong & Undo Cost (Avoiding a `T-5414`-Style Grind)

1. **`net/cycle.rs::stops()` Auto widening silently changes platform choice on real saves (NYC/Tallinn).**
   - *Failure mode:* Widening `stops()` (`net/cycle.rs:590`) to accept other stop nodes in a station/complex without preserving the current-node preference (`AUTO_MOVE_TIE_S` / `0.01` tie-break) can cause Auto stops on complex stations or split legs to jump platforms on reload, drifting NYC rail trips >1% or breaking `perdir_tests.rs`.
   - *Mitigation:* Keep `arr == node` strictly preferred over complex siblings unless `node` cannot serve the arrival way (or sibling is strictly cheaper in real seconds, not tie-break noise), and run the NYC/Tallinn real-save diff *immediately* after updating `stops()` and before deleting `perdir.rs`.
   - *Undo cost:* Low (~15 lines isolated in `net/cycle.rs:590-620`).

2. **Deleting `line_plats` breaks subtle `exact` + `Op::Line`/`Op::Back` undo ordering (T-5197) or `wasm/platforms.rs:1163` UI rows.**
   - *Failure mode:* Four sites (`wasm/links.rs:1268`, `wasm/stations.rs:973`, `world/ops.rs:668, 901`, `world/reroute.rs:257`) have T-5197 workarounds specifically for `set_line` tidying `line_plats` against `stops`. Meanwhile `wasm/platforms.rs:1163-1167` reads `d.plats` to render platform circles for multi-platform stations. Missing the latter breaks the platform picker UI; keeping the former causes compile errors or dead code.
   - *Mitigation:* Migrate `wasm/platforms.rs:1163-1167` and `platgoal.rs:286, 308` to `runs` in the first pass, delete all four T-5197 `plats` workarounds together, and verify `wasm/exact_tests.rs` + `wasm/plats_tests.rs` right away.
   - *Undo cost:* Low if done in one clean pass; high if mixed with save-decode changes.

3. **Order-of-operations trap: `T-5472` drift + `docs/track-rules.md` row check + `checks/deletes.mjs` comment hits.**
   - *Failure mode:* Starting T-5484 edits before re-grepping post-`T-5472` callers, or leaving `R24`/`R29` pointing at deleted `find_hop_strict`/`find_hop`, or leaving any of the 25 comment-only symbol hits, causes repeated late-stage gate failures (`deletes.mjs` and the newly enabled rules row check) — the exact shape of a multi-run grind.
   - *Mitigation (strict 3-step sequence):*
     1. Re-grep the `## Deletes` symbol list once `T-5472` lands and fix `docs/track-rules.md` `R24`/`R29` (plus `R18`/`R23`) up front.
     2. Land the `net/cycle.rs::stops()` + `save/` Option A migration + non-test caller switch first while compiling tests, then delete `perdir.rs`/`platgoal.rs`/`runs.rs`/`net.rs` symbols in one commit-sized pass.
     3. Migrate the test manifest file-by-file using one shared test helper (`runs_picks(net, l)` / `runs_plats(net, l)`), scrub comment hits, and run `agent_cargo.py test`, real-save round-trip, and `t1826-saves.mjs`.
